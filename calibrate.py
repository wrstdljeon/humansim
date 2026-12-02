#!/usr/bin/env python3
"""Step 2 of 2: fix the rulebook with your real users.

Reads an app event log (CSV), measures what real users actually did, and moves
each rulebook number from the AI's guess toward the data. How far it moves
depends on how much data backs it and how sure the AI was (its low/high range):
lots of data wins, a little data nudges.

Then it checks itself honestly: it fits on older users, predicts the newest
users it never saw, and compares that prediction with (a) the AI-only rulebook
and (b) a simple baseline ("new users will behave like past users").

    python make_fake_log.py                              # no real data yet? make a pretend log
    python calibrate.py --events data/fake_caloriepeek_events.csv
    python calibrate.py --events data/fake_caloriepeek_events.csv --whatif trial_days=5
    python calibrate.py --events real_log.csv --app config/apps/caloriepeek.ai.yaml --whatif price=6.99

Log columns: device_id, timestamp, event, screen, source, price  (see humansim/appmodel.py)
Writes: <app>.calibrated.yaml (fitted on ALL users) and output/calibration/<app>.md
"""
import argparse
import copy
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from humansim.appmodel import (BLOCKS, DAY, AppSim, EventLog, PersonaTerms, apply_overrides,  # noqa: E402
                               attenuation, fmt_metric, load_rulebook, load_schema, logit,
                               lognormal_mean_sd, lognormal_params, metrics, new_users,
                               parse_overrides, retention_b, save_rulebook, val)
from humansim.catalog import ConfigError  # noqa: E402

Z90 = 1.645
SHOW = ["day1_retention", "day7_retention", "paid_by_day7", "revenue_per_100_installs",
        "sessions_per_active_day", "avg_session_seconds", "paywall_conversion",
        "share_photo_logs", "share_manual_logs"]


# ------------------------------------------------------------------ extraction
def extract(log: EventLog, rb: dict) -> dict:
    """Turn the raw log into what each rulebook number needs."""
    screens = rb["screens"]
    meal_screens = {s for s, sp in screens.items() if sp.get("logs_meal")}
    dwell = defaultdict(list)
    trans = defaultdict(lambda: defaultdict(int))
    sess_per_day = []
    opens_by_block = defaultdict(int)
    ret_rows = []                       # (d, subscribed, trial_over, active)
    pay_rows = []                       # (log1p meals, blocked, price, bought)
    unknown = defaultdict(int)
    trial = int(rb["trial_days"])
    for dev, evs in log.by_dev.items():
        d0 = int(evs[0][0] // DAY)
        buy_t = next((e[0] for e in evs if e[1] == "purchased"), None)
        meals = 0
        per_day = defaultdict(int)
        for d, s in log.sessions(dev):
            per_day[d] += 1
            h = (s[0][0] % DAY) / 3600
            for b, (lo, hi) in BLOCKS.items():
                if lo <= h < hi or lo <= h + 24 < hi:
                    opens_by_block[b] += 1
                    break
            views = [(i, e) for i, e in enumerate(s) if e[1] == "screen_view"]
            for j, (i, e) in enumerate(views):
                scr = e[2]
                if scr not in screens:
                    unknown[scr] += 1
                    continue
                nxt_t = next((x[0] for x in s[i + 1:] if x[1] in ("screen_view", "app_background")), None)
                if nxt_t is not None:
                    dwell[scr].append(max(1.0, nxt_t - e[0]))
                if scr == "paywall":
                    end_i = next((k for k in range(i + 1, len(s)) if s[k][1] in ("screen_view", "app_background")), len(s))
                    bought = any(x[1] == "purchased" for x in s[i + 1:end_i])
                    pay_rows.append((math.log1p(meals), e[3] == "blocked", e[4] or rb.get("price"), bought))
                    continue
                if scr in meal_screens:
                    meals += 1
                # intended next screen (a paywall from a Pro tap means they wanted log_photo)
                if j + 1 < len(views):
                    nx = views[j + 1][1]
                    to = "log_photo" if nx[2] == "paywall" and nx[3] == "photo" else nx[2]
                    trans[scr][to] += 1
                elif s[-1][1] == "app_background":
                    trans[scr]["end"] += 1
        sess_per_day += list(per_day.values())
        obs_days = int((log.obs_end - d0 * DAY) // DAY)
        for d in range(1, obs_days):
            sub = buy_t is not None and buy_t < (d0 + d) * DAY
            ret_rows.append((d, sub, d >= trial, d in per_day))
    return dict(dwell=dwell, trans=trans, sess=np.array(sess_per_day, float), blocks=opens_by_block,
                ret=np.array(ret_rows, float).reshape(-1, 4), pay=np.array(pay_rows, float).reshape(-1, 4),
                unknown=dict(unknown))


# ------------------------------------------------------------------ fitting
def prior_sd(node, f, default):
    """A 90% range on the transformed scale -> prior sd. No range -> default."""
    if isinstance(node, dict) and "low" in node and "high" in node:
        lo, hi = f(node["low"]), f(node["high"])
        if hi > lo:
            return (hi - lo) / (2 * Z90)
    return default


def data_num(old, value, n, low=None, high=None):
    d = {"value": round(float(value), 4)}
    if low is not None:
        d["low"], d["high"] = round(float(low), 4), round(float(high), 4)
    d["source"] = "data" if n else (old.get("source", "guess") if isinstance(old, dict) else "guess")
    d["prior"] = round(float(val(old)), 4)
    d["n"] = int(n)
    return d


def match_sessions(rb, log: EventLog, x: dict, schema, seed: int, rounds: int = 2):
    """The simulator drops sessions that overlap or start before install, so the raw
    sessions-per-day average undershoots the parameter. Simulate the same users,
    compare, rescale the extra-sessions part."""
    if not len(x["sess"]) or not log.by_dev:
        return
    target = float(x["sess"].mean())
    node = rb["usage"]["sessions_per_active_day"]
    users = log.users()[:1500]
    for _ in range(rounds):
        m = metrics(EventLog.from_rows(AppSim(rb, schema).simulate(users, seed=seed + 7), log.obs_end))
        got = m["sessions_per_active_day"]
        if got > 1:
            node["value"] = round(max(1.0, 1 + (node["value"] - 1) * (target - 1) / (got - 1)), 4)


def fit(rb: dict, x: dict, schema, seed: int, log: EventLog | None = None) -> tuple[dict, list]:
    new = copy.deepcopy(rb)
    cal = rb.get("calibration", {})
    n0 = float(cal.get("prior_weight", 30))
    dsd = float(cal.get("default_logodds_sd", 1.0))
    ch = []

    # dwell: lognormal, prior worth n0 visits
    for s, sp in new["screens"].items():
        obs = np.log(np.array(x["dwell"].get(s, []), float))
        mu0, s0 = lognormal_params(val(sp["dwell"]["mean"]), val(sp["dwell"]["sd"]))
        n = len(obs)
        if n:
            mu = (n0 * mu0 + obs.sum()) / (n0 + n)
            sig = math.sqrt((n0 * s0 ** 2 + (n - 1) * obs.var(ddof=1 if n > 1 else 0)) / (n0 + n - 1)) if n > 1 else s0
        else:
            mu, sig = mu0, s0
        m, sd = lognormal_mean_sd(mu, sig)
        old = sp["dwell"]["mean"]
        sp["dwell"]["mean"] = data_num(old, m, n)
        sp["dwell"]["sd"] = data_num(sp["dwell"]["sd"], sd, n)
        ch.append((f"dwell mean {s} (s)", val(old), m, n))

    # transitions: Dirichlet, prior worth n0 moves per screen
    for frm, row in new["transitions"].items():
        opts = list(row["probs"])
        cnt = x["trans"].get(frm, {})
        N = sum(cnt.get(o, 0) for o in opts)
        post = {o: (n0 * row["probs"][o] + cnt.get(o, 0)) / (n0 + N) for o in opts}
        z = sum(post.values())
        new["transitions"][frm] = {"probs": {o: round(v / z, 4) for o, v in post.items()},
                                   "source": "data" if N else row.get("source", "guess"), "n": int(N)}
        for o in opts:
            ch.append((f"next {frm} -> {o}", row["probs"][o], post[o] / z, N))

    # usage
    u = new["usage"]
    sess = x["sess"]
    old = u["sessions_per_active_day"]
    v = (n0 * val(old) + sess.sum()) / (n0 + len(sess))
    u["sessions_per_active_day"] = data_num(old, max(1.0, v), len(sess))
    ch.append(("sessions per active day", val(old), v, len(sess)))
    hb = u["hour_blocks"]["probs"]
    N = sum(x["blocks"].values())
    post = {b: (n0 * hb[b] + x["blocks"].get(b, 0)) / (n0 + N) for b in hb}
    z = sum(post.values())
    for b in hb:
        ch.append((f"opens in {b}h", hb[b], post[b] / z, N))
    u["hour_blocks"] = {"probs": {b: round(v / z, 4) for b, v in post.items()}, "source": "data" if N else "llm", "n": int(N)}

    # retention: maximum a posteriori fit of the base curve + multipliers
    r = new["retention"]
    R = x["ret"]
    mx = float(r.get("max_daily", 0.95))
    lg = lambda p: logit(min(max(p, 1e-4), 0.999))
    names = ["day1", "day7", "subscriber_multiplier", "post_trial_multiplier"]
    tf = [lg, lg, lambda v: math.log(max(v, 1e-3)), lg]
    th0 = np.array([tf[i](val(r[k])) for i, k in enumerate(names)])
    sds = np.array([prior_sd(r[k], tf[i], 0.5) for i, k in enumerate(names)])

    def untf(th):
        s = 1 / (1 + np.exp(-th))
        return s[0], s[1], math.exp(th[2]), s[3]

    def nll(th):
        r1, r7, S, P = untf(th)
        b = retention_b(r1, r7)
        d, sub, over, y = R.T
        p = r1 * d ** (-b) * np.where(sub > 0, S, np.where(over > 0, P, 1.0))
        p = np.clip(p, 1e-6, mx)
        return -(y * np.log(p) + (1 - y) * np.log1p(-p)).sum() + 0.5 * (((th - th0) / sds) ** 2).sum()

    if len(R):
        th = minimize(nll, th0, method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-4, fatol=1e-3)).x
        fitted = untf(th)
    else:
        fitted = untf(th0)
    nret = len(R)
    nsub = int(R[:, 1].sum()) if nret else 0
    npost = int(((R[:, 1] == 0) & (R[:, 2] == 1)).sum()) if nret else 0
    for k, v, n in zip(names, fitted, [nret, nret, nsub, npost]):
        ch.append((f"retention {k}", val(r[k]), v, n))
        r[k] = data_num(r[k], v, n)

    # paywall: fit population-average log-odds per showing, convert to per-person terms
    pw = new["paywall"]
    P = x["pay"]
    terms = PersonaTerms(rb, schema, 2000, seed)
    k = attenuation(terms.spread_var(rb))
    ref = float(rb.get("reference_price", rb["price"]))
    pn = ["constant", "meals_effect", "blocked_effect", "price_coef"]
    b0 = np.array([val(pw[n]) for n in pn]) / k
    bsd = np.array([prior_sd(pw[n], lambda v: v, dsd) for n in pn]) / k
    prices = set(P[:, 2]) if len(P) else set()
    if len(P):
        X = np.column_stack([np.ones(len(P)), P[:, 0], P[:, 1], np.log(P[:, 2] / ref)])
        y = P[:, 3]

        def nllp(b):
            z = X @ b
            return (np.logaddexp(0, z) - y * z).sum() + 0.5 * (((b - b0) / bsd) ** 2).sum()

        def grad(b):
            p = 1 / (1 + np.exp(-(X @ b)))
            return X.T @ (p - y) + (b - b0) / bsd ** 2

        bhat = minimize(nllp, b0, jac=grad, method="L-BFGS-B").x
    else:
        bhat = b0
    for i, n in enumerate(pn):
        nn = len(P) if (n != "price_coef" or len(prices) > 1) else 0
        ch.append((f"paywall {n}", val(pw[n]), bhat[i] * k, nn))
        pw[n] = data_num(pw[n], bhat[i] * k, nn)
    if len(prices) <= 1:
        pw["price_coef"]["note"] = "only one price in the data: price effect stays at the AI/hand-set value"
    if log is not None:
        match_sessions(new, log, x, schema, seed)
        for i, c in enumerate(ch):
            if c[0] == "sessions per active day":
                ch[i] = (c[0], c[1], val(new["usage"]["sessions_per_active_day"]), c[3])
    return new, ch


# ------------------------------------------------------------------ validation
def simulate_like(rb, schema, log: EventLog, reps: int, seed: int) -> dict:
    users = log.users()
    ms = []
    for r in range(reps):
        rows = AppSim(rb, schema).simulate(users, seed=seed + 100 + r)
        ms.append(metrics(EventLog.from_rows(rows, log.obs_end)))
    return {k: float(np.nanmean([m[k] for m in ms])) for k in ms[0]}


def rel_err(pred, real):
    if real != real or pred != pred or real == 0:
        return float("nan")
    return abs(pred - real) / abs(real)


def fresh_metrics(rb, schema, n, seed, reps):
    ms = []
    for r in range(reps):
        users = new_users(n, 35, seed + r, install_days=7)
        ms.append(metrics(EventLog.from_rows(AppSim(rb, schema).simulate(users, seed=seed + r), 35 * DAY)))
    return {k: float(np.nanmean([m[k] for m in ms])) for k in ms[0]}


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", required=True, help="event log CSV")
    ap.add_argument("--app", default=str(ROOT / "config/apps/caloriepeek.ai.yaml"),
                    help="rulebook to start from (default: the AI-filled one)")
    ap.add_argument("--config", default=str(ROOT / "config"))
    ap.add_argument("--holdout", type=float, default=0.25, help="share of newest installs kept for the check")
    ap.add_argument("--reps", type=int, default=3, help="simulation repeats per prediction")
    ap.add_argument("--whatif", action="append", default=[], help="key=value change to test, e.g. trial_days=5")
    ap.add_argument("--whatif-users", type=int, default=3000)
    ap.add_argument("--truth", help="fake-data only: the hidden rulebook that made the log, to grade the fit")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="calibrated rulebook path (default <app>.calibrated.yaml)")
    a = ap.parse_args()

    app_path = Path(a.app)
    stem = app_path.stem.replace(".ai", "").replace(".calibrated", "")
    out = Path(a.out) if a.out else app_path.with_name(stem + ".calibrated.yaml")
    try:
        rb = load_rulebook(app_path)
        schema = load_schema(Path(a.config))
        log = EventLog.read(Path(a.events))
        whatif = parse_overrides(a.whatif)
        truth = load_rulebook(Path(a.truth)) if a.truth else None
    except ConfigError as e:
        raise SystemExit(f"CONFIG ERROR: {e}")

    devs = sorted(log.by_dev, key=lambda d: log.by_dev[d][0][0])
    n_test = int(len(devs) * a.holdout)
    train, test = log.subset(devs[:len(devs) - n_test]), log.subset(devs[len(devs) - n_test:])
    print(f"event log: {len(devs):,} users, {sum(len(v) for v in log.by_dev.values()):,} events, "
          f"{log.obs_end / DAY:.0f} days. Check: fit on {len(train.by_dev):,} older users, "
          f"predict the {len(test.by_dev):,} newest.")

    # 1) honest check on held-out users
    xs = extract(train, rb)
    if xs["unknown"]:
        print(f"  note: screens in the log but not in the rulebook (ignored): {xs['unknown']}")
    cal_train, _ = fit(rb, xs, schema, a.seed, train)
    real = metrics(test)
    pred_prior = simulate_like(rb, schema, test, a.reps, a.seed)
    pred_cal = simulate_like(cal_train, schema, test, a.reps, a.seed)
    naive = metrics(train)

    # 2) final fit on everyone
    x_all = extract(log, rb)
    cal, changes = fit(rb, x_all, schema, a.seed, log)
    save_rulebook(cal, out, header=f"""# =====================================================================
# CALIBRATED RULEBOOK (step 2 of 2). Written by calibrate.py
#   started from: {app_path.name}    event log: {Path(a.events).name} ({len(devs):,} users)
# `source: data` numbers were moved toward what real users did; `prior` is the
# value before, `n` how many observations backed the change.
# Persona effects are not in the log, so they keep their earlier values.
# =====================================================================""")

    lines = []
    P = lines.append
    P(f"# Calibration report: {rb.get('app')}\n")
    P(f"Started from `{app_path.name}`, event log `{Path(a.events).name}`: {len(devs):,} users, "
      f"{log.obs_end / DAY:.0f} days. Output: `{out.name}`.\n")
    P(f"## 1. Check on users the fit never saw\n\nFit on the {len(train.by_dev):,} older installs, "
      f"then predicted the {len(test.by_dev):,} newest.\n")
    P("| Metric | Real (held-out) | AI-only rulebook | Calibrated | Baseline: same as past users |")
    P("|---|---|---|---|---|")
    errs = defaultdict(list)
    for k in SHOW:
        P(f"| {k} | {fmt_metric(k, real[k])} | {fmt_metric(k, pred_prior[k])} | "
          f"{fmt_metric(k, pred_cal[k])} | {fmt_metric(k, naive[k])} |")
        for name, pr in (("AI-only", pred_prior), ("calibrated", pred_cal), ("baseline", naive)):
            e = rel_err(pr[k], real[k])
            if e == e:
                errs[name].append(e)
    avg = {n: float(np.mean(v)) for n, v in errs.items()}
    P(f"\n**Average error:** AI-only {avg['AI-only']:.0%}, calibrated {avg['calibrated']:.0%}, "
      f"baseline {avg['baseline']:.0%}.\n")
    P("How to read it: calibration should beat the AI-only rulebook clearly. On numbers like these it "
      "should roughly match the simple baseline, since both learn from past users. The model's extra "
      "value is answering what-if questions the baseline can't, like a longer trial or a new price.\n")

    P("## 2. What changed (fit on all users)\n")
    hdr = "| Number | Before | After | Real data (n) |" + (" Truth (fake data) |" if truth else "")
    P(hdr)
    P("|---|---|---|---|" + ("---|" if truth else ""))
    tv = truth_values(truth) if truth else {}
    for path, old, newv, n in changes:
        row = f"| {path} | {old:.3g} | {newv:.3g} | {n:,} |"
        if truth:
            t = tv.get(path)
            row += f" {t:.3g} |" if t is not None else " |"
        P(row)
    if len(set(x_all["pay"][:, 2])) <= 1:
        P("\nOnly one price appears in the log, so the price effect stays at its earlier value. "
          "Run a real price test to learn it.")

    if whatif:
        P(f"\n## 3. What if: {', '.join(f'{k}={v}' for k, v in whatif.items())}\n")
        P(f"Fresh population of {a.whatif_users:,} installs, {a.reps} repeats each.\n")
        books = [("AI-only", rb), ("Calibrated", cal)] + ([("Truth (fake data)", truth)] if truth else [])
        res = {}
        for name, b in books:
            base = fresh_metrics(b, schema, a.whatif_users, a.seed + 500, a.reps)
            chg = fresh_metrics(apply_overrides(b, whatif), schema, a.whatif_users, a.seed + 500, a.reps)
            res[name] = (base, chg)
        P("| Metric | " + " | ".join(f"{n}: now → what-if" for n, _ in books) + " |")
        P("|---|" + "---|" * len(books))
        for k in ["day7_retention", "paid_by_day7", "revenue_per_100_installs", "paywall_conversion"]:
            P(f"| {k} | " + " | ".join(f"{fmt_metric(k, res[n][0][k])} → {fmt_metric(k, res[n][1][k])}"
                                         for n, _ in books) + " |")
        if truth:
            P("\nWith fake data you can grade the what-if: the calibrated column should sit closer to the "
              "truth column than the AI-only one. Caveat: the fake truth uses the same kind of model, "
              "so this is an optimistic test. Real users can behave in ways the model's shape can't express.")

    rep = ROOT / "output/calibration" / f"{stem}.md"
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {out}\nwrote {rep}")


def truth_values(t: dict) -> dict:
    out = {}
    for s, sp in t["screens"].items():
        out[f"dwell mean {s} (s)"] = val(sp["dwell"]["mean"])
    for frm, row in t["transitions"].items():
        for o, p in row["probs"].items():
            out[f"next {frm} -> {o}"] = p
    out["sessions per active day"] = val(t["usage"]["sessions_per_active_day"])
    for b, p in t["usage"]["hour_blocks"]["probs"].items():
        out[f"opens in {b}h"] = p
    for k in ("day1", "day7", "subscriber_multiplier", "post_trial_multiplier"):
        out[f"retention {k}"] = val(t["retention"][k])
    for k in ("constant", "meals_effect", "blocked_effect", "price_coef"):
        out[f"paywall {k}"] = val(t["paywall"][k])
    return out


if __name__ == "__main__":
    main()
