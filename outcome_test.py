#!/usr/bin/env python3
"""The real test: predict a change BEFORE you ship it, then check what real users did.

Step 1, before shipping (locks the prediction with a timestamp):
    python outcome_test.py predict --events data/caloriepeek_events.csv \
        --change trial_days=5 --ship-date 2026-12-15 --name trial5

Step 2, ship the change in the app on the ship date and wait about 2 weeks
(every new install needs 8+ days of watching for day-7 numbers).

Step 3, after (compares real before vs after with the locked prediction):
    python outcome_test.py check --name trial5 --events data/caloriepeek_events.csv

Writes output/outcome/<name>.prediction.json (step 1, never overwritten unless
--force) and output/outcome/<name>.md (step 3).

How it is scored: we compare CHANGES, not levels. Real change = users who
installed after the ship date minus users who installed before. Predicted change
= the calibrated model with the change minus without it. Two rivals:
the AI-only rulebook (no real data) and "nothing changes" (predicts 0).
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from calibrate import extract, fit  # noqa: E402
from humansim.appmodel import (DAY, AppSim, EventLog, apply_overrides, fmt_metric, load_rulebook,  # noqa: E402
                               load_schema, metrics, new_users, parse_overrides)
from humansim.catalog import ConfigError  # noqa: E402

KEYS = ["day1_retention", "day7_retention", "paid_by_day7", "revenue_per_100_installs",
        "paywall_conversion", "sessions_per_active_day", "share_photo_logs"]
OUT = ROOT / "output/outcome"


def sim_effect(rb, change, schema, n, seed, reps):
    """Per-repeat (with change) - (without), same random users both ways."""
    per = []
    chg_rb = apply_overrides(rb, change)
    for r in range(reps):
        users = new_users(n, 35, seed + r, install_days=7)
        b = metrics(EventLog.from_rows(AppSim(rb, schema).simulate(users, seed=seed + r), 35 * DAY))
        c = metrics(EventLog.from_rows(AppSim(chg_rb, schema).simulate(users, seed=seed + r), 35 * DAY))
        per.append({k: c[k] - b[k] for k in KEYS})
    out = {}
    for k in KEYS:
        v = np.array([p[k] for p in per], float)
        v = v[~np.isnan(v)]
        out[k] = dict(mid=float(v.mean()) if len(v) else None,
                      lo=float(np.percentile(v, 5)) if len(v) else None,
                      hi=float(np.percentile(v, 95)) if len(v) else None)
    return out


WINDOW = 14   # compare every user's first 14 days, so both groups have the same app age


def split(log: EventLog, ship: datetime):
    """Before: installed before the ship date, watched only until it. After: installed on/after."""
    cut = (ship - log.base).total_seconds()
    before, after = {}, {}
    for d, evs in log.by_dev.items():
        end = evs[0][0] + WINDOW * DAY
        if evs[0][0] < cut:
            before[d] = [e for e in evs if e[0] < min(cut, end)]
        else:
            after[d] = [e for e in evs if e[0] < end]
    return EventLog(before, cut, log.base), EventLog(after, log.obs_end, log.base)


def boot_change(before: EventLog, after: EventLog, n=300, seed=0):
    rng = np.random.default_rng(seed)
    bd, ad = list(before.by_dev), list(after.by_dev)
    diffs = {k: [] for k in KEYS}
    for _ in range(n):
        b = metrics(before.subset(rng.choice(bd, len(bd))))
        a = metrics(after.subset(rng.choice(ad, len(ad))))
        for k in KEYS:
            diffs[k].append(a[k] - b[k])
    out = {}
    for k, v in diffs.items():
        v = np.array(v, float)
        v = v[~np.isnan(v)]
        out[k] = (float(np.percentile(v, 5)), float(np.percentile(v, 95))) if len(v) else (None, None)
    return out


def fmt_d(k, x):
    if x is None or x != x:
        return "n/a"
    if k in ("revenue_per_100_installs",):
        return f"{x:+.0f}"
    if k == "sessions_per_active_day":
        return f"{x:+.2f}"
    return f"{100 * x:+.1f} pts"


def cmd_predict(a):
    path = OUT / f"{a.name}.prediction.json"
    if path.exists() and not a.force:
        raise SystemExit(f"{path} already exists. A prediction is locked once made; use --force only "
                         "if the change has NOT shipped yet.")
    ship = datetime.fromisoformat(a.ship_date)
    if ship.date() < datetime.now().date() and not a.force:
        raise SystemExit("ship date is in the past: a prediction must be made before the change ships.")
    rb = load_rulebook(Path(a.app))
    schema = load_schema(Path(a.config))
    log = EventLog.read(Path(a.events))
    change = parse_overrides(a.change)
    print(f"fitting on {len(log.by_dev):,} real users ...")
    cal, _ = fit(rb, extract(log, rb), schema, a.seed, log)
    print("simulating the change ...")
    pred = dict(
        name=a.name, change=change, ship_date=a.ship_date,
        made_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        events_file=Path(a.events).name, events_sha256=hashlib.sha256(Path(a.events).read_bytes()).hexdigest(),
        users_in_log=len(log.by_dev), app=Path(a.app).name,
        calibrated=sim_effect(cal, change, schema, a.users, a.seed + 900, a.reps),
        ai_only=sim_effect(rb, change, schema, a.users, a.seed + 900, a.reps),
        now=metrics(log),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(pred, indent=2))
    print(f"\nPredicted change from {change} (calibrated model, 90% range):")
    for k in KEYS:
        p = pred["calibrated"][k]
        print(f"  {k:26s} {fmt_d(k, p['mid'])}  ({fmt_d(k, p['lo'])} to {fmt_d(k, p['hi'])})")
    print(f"\nlocked -> {path}\nShip the change on {a.ship_date}, wait ~2 weeks, then run: "
          f"python outcome_test.py check --name {a.name} --events <new log>")


def cmd_check(a):
    pred = json.loads((OUT / f"{a.name}.prediction.json").read_text())
    log = EventLog.read(Path(a.events))
    ship = datetime.fromisoformat(pred["ship_date"])
    before, after = split(log, ship)
    days_after = (log.obs_end - (ship - log.base).total_seconds()) / DAY
    if not after.by_dev:
        raise SystemExit("no installs on/after the ship date yet.")
    mb, ma = metrics(before), metrics(after)
    ci = boot_change(before, after, a.boot, a.seed)
    L = []
    P = L.append
    P(f"# Real-outcome test: {pred['name']}\n")
    P(f"Change: `{', '.join(f'{k}={v}' for k, v in pred['change'].items())}`, shipped {pred['ship_date']}. "
      f"Prediction locked {pred['made_at']} from {pred['users_in_log']:,} users.\n")
    P(f"Real users: {len(before.by_dev):,} installed before, {len(after.by_dev):,} after "
      f"({days_after:.0f} days of data after shipping). Each user counts for their first {WINDOW} days.\n")
    P("| Metric | Before (real) | After (real) | Real change (90% range) | Calibrated predicted | "
      "AI-only predicted | Nothing changes |")
    P("|---|---|---|---|---|---|---|")
    score = {"calibrated": [], "ai_only": [], "zero": []}
    hits = dirs = 0
    for k in KEYS:
        real = ma[k] - mb[k]
        lo, hi = ci[k]
        pc, pa = pred["calibrated"][k]["mid"], pred["ai_only"][k]["mid"]
        P(f"| {k} | {fmt_metric(k, mb[k])} | {fmt_metric(k, ma[k])} | {fmt_d(k, real)} "
          f"({fmt_d(k, lo)} to {fmt_d(k, hi)}) | {fmt_d(k, pc)} | {fmt_d(k, pa)} | {fmt_d(k, 0)} |")
        if real == real and pc is not None and lo is not None:
            scale = max(hi - lo, 1e-9)            # error in units of the real uncertainty
            score["calibrated"].append(abs(pc - real) / scale)
            score["ai_only"].append(abs(pa - real) / scale)
            score["zero"].append(abs(real) / scale)
            hits += lo <= pc <= hi
            if not (lo <= 0 <= hi):               # only grade direction when the real change is clear
                dirs += 1
                score.setdefault("dir_ok", []).append(np.sign(pc) == np.sign(real))
    n = len(score["calibrated"])
    avg = {k: float(np.mean(v)) for k, v in score.items() if k != "dir_ok" and v}
    P("\n## Verdict\n")
    P(f"- Calibrated prediction inside the real 90% range: **{hits} of {n}** metrics.")
    if dirs:
        P(f"- Right direction where the real change is clear: **{sum(score['dir_ok'])} of {dirs}**.")
    else:
        P("- No metric changed clearly yet (every real range includes 0). Wait for more installs.")
    P(f"- Average miss (in widths of the real range; lower is better): calibrated {avg['calibrated']:.2f}, "
      f"AI-only {avg['ai_only']:.2f}, nothing-changes {avg['zero']:.2f}.")
    win = avg["calibrated"] < avg["zero"]
    P(f"- {'humansim beat' if win else 'humansim did NOT beat'} the 'nothing changes' guess"
      f"{' and' if win else ', and'} {'beat' if avg['calibrated'] < avg['ai_only'] else 'did not beat'} "
      "its own AI-only rulebook.\n")
    P("## Caveats\n")
    P("- Before vs after is not a randomized test: season, ads or App Store featuring can move numbers too. "
      "A real A/B split (half of new installs get the change) removes that.")
    P("- With few installs the real ranges are wide, so many predictions 'pass' easily. Trust the result "
      "more when each side has a few hundred installs.")
    if days_after < 14:
        P(f"- Only {days_after:.0f} days since shipping; day-7 numbers need installs with 8+ days of data.")
    OUT.mkdir(parents=True, exist_ok=True)
    rep = OUT / f"{a.name}.md"
    rep.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwrote {rep}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict", help="before shipping: fit on real users and lock a prediction")
    p.add_argument("--events", required=True)
    p.add_argument("--change", action="append", required=True, help="key=value, e.g. trial_days=5")
    p.add_argument("--ship-date", required=True, help="YYYY-MM-DD the change goes live")
    p.add_argument("--name", required=True)
    p.add_argument("--app", default=str(ROOT / "config/apps/caloriepeek.ai.yaml"))
    p.add_argument("--config", default=str(ROOT / "config"))
    p.add_argument("--users", type=int, default=3000)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true")
    c = sub.add_parser("check", help="after shipping: compare real users with the locked prediction")
    c.add_argument("--name", required=True)
    c.add_argument("--events", required=True)
    c.add_argument("--boot", type=int, default=300)
    c.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    try:
        cmd_predict(a) if a.cmd == "predict" else cmd_check(a)
    except ConfigError as e:
        raise SystemExit(f"CONFIG ERROR: {e}")


if __name__ == "__main__":
    main()
