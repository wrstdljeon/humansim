#!/usr/bin/env python3
"""Step 1 of 2: let the AI fill in the rulebook ONCE.

Asks an LLM plain questions about real people ("out of 100 people on this
screen, where do they go next?"), with a low / typical / high range, turns the
answers into the rulebook's numbers, and saves a new rulebook. Simulations then
read that file: no more LLM calls ("ask the expert once, tape the answers to the wall").

    python llm_priors.py                                   # mock AI (free, offline) -> caloriepeek.ai.yaml
    python llm_priors.py --backend anthropic               # real Claude (needs ANTHROPIC_API_KEY)
    python llm_priors.py --backend anthropic --samples 5 --model claude-opus-5-5
    python llm_priors.py --known day7_retention=0.09 --known paid_by_day7=0.05
                                                           # sanity-check the AI against numbers you know

Answers are cached (cache/llm_priors.json): re-running is free unless the
question, app description, model or sample count changes.
Step 2 is calibrate.py, which fixes these numbers with your real event log.
"""
import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from humansim.appmodel import (AppSim, EventLog, PersonaTerms, attenuation, fmt_metric,  # noqa: E402
                               load_rulebook, load_schema, lognormal_mean_sd, logit, metrics,
                               new_users, save_rulebook, val)
from humansim.catalog import ConfigError  # noqa: E402

PROMPT_VERSION = "p1"
PRICES = {"haiku": (1.0, 5.0), "sonnet": (3.0, 15.0), "opus": (5.0, 25.0)}   # $ per M tokens (approx.)
Z90 = 1.645

SYSTEM = """You are an expert in consumer mobile-app behavior and product analytics.
You estimate how REAL users behave in a specific app, not ideal users.
Real people are less rational, less consistent and lazier than they say; most installers
barely use an app; most people never pay. Use what you know from app analytics
benchmarks and behavioral research. Give your honest best estimate and a range that
you are 90% sure contains the true value. Reply with ONLY a JSON object, no prose."""


# ------------------------------------------------------------------ questions
def app_context(rb: dict) -> str:
    lines = [f"APP: {rb.get('app')} - {rb.get('description', '')}",
             f"Monthly subscription: ${rb.get('price')}. Free trial: {rb['trial_days']} days of manual logging; "
             "after the trial, logging is blocked until the user subscribes.",
             "Screens:"]
    for s, sp in rb["screens"].items():
        extra = " (Pro only: a non-subscriber who taps it sees the paywall)" if sp.get("requires_pro") else ""
        lines.append(f"  - {s}: {sp.get('desc', s)}{extra}")
    return "\n".join(lines)


def screen_label(rb, s):
    return "close the app" if s == "end" else f"{s} ({rb['screens'][s].get('desc', s)})"


def build_questions(rb: dict) -> list[dict]:
    qs = []
    for s in rb["screens"]:
        qs.append(dict(id=f"dwell:{s}", kind="range",
                       text=f"When a user opens the '{s}' screen ({rb['screens'][s].get('desc', s)}), "
                            "how many SECONDS do they stay before moving on? Give low and high so that 90% "
                            "of visits fall between them.",
                       fields=["low_seconds", "typical_seconds", "high_seconds"]))
    for frm, row in rb["transitions"].items():
        opts = list(row["probs"])
        qs.append(dict(id=f"next:{frm}", kind="counts", options=opts,
                       text=f"Out of 100 users who just finished on the '{frm}' screen, how many go next to each "
                            "option? Counts must sum to 100. Options:\n" +
                            "\n".join(f"  {o}: {screen_label(rb, o)}" for o in opts) +
                            '\nReply as {"counts": {option: number, ...}}'))
    qs.append(dict(id="sessions", kind="range",
                   text="On a day an active user opens this app at all, how many separate times do they open it "
                        "that day (average across users)?",
                   fields=["low", "typical", "high"]))
    blocks = list(rb["usage"]["hour_blocks"]["probs"])
    qs.append(dict(id="hours", kind="counts", options=blocks,
                   text="Out of 100 app opens, how many happen in each part of the day (local time, hours "
                        f"24h)? Blocks: {', '.join(blocks)}. Counts must sum to 100. "
                        'Reply as {"counts": {block: number, ...}}'))
    qs.append(dict(id="retention", kind="fixed",
                   text="Out of 100 people who install this app, how many open it again on day 1 (the day after "
                        "install), on day 7, and on day 30? Include a 90% range for each.",
                   fields=["day1", "day1_low", "day1_high", "day7", "day7_low", "day7_high", "day30"]))
    qs.append(dict(id="subscriber_multiplier", kind="range",
                   text="In their first month, how many times more likely is a paying subscriber to open the app on "
                        "a given day than a non-paying user still in the free trial? (e.g. 2 = twice as likely)",
                   fields=["low", "typical", "high"]))
    qs.append(dict(id="post_trial", kind="range",
                   text="After the free trial ends and logging is blocked, take 100 non-subscribers who would "
                        "otherwise have opened the app on a given day. How many still open it?",
                   fields=["low", "typical", "high"]))
    price, hi = float(rb.get("reference_price", rb.get("price"))), round(float(rb.get("reference_price", rb.get("price"))) * 1.4, 2)
    qs.append(dict(id="paywall", kind="fixed", hi_price=hi,
                   text=f"Each time the paywall is shown, out of 100 such showings how many end in a purchase?\n"
                        f"  light_trial: price ${price}, still in the trial, user has logged 1 meal so far\n"
                        f"  heavy_trial: price ${price}, still in the trial, user has logged 10 meals so far\n"
                        f"  trial_over:  price ${price}, trial ended and logging is blocked, user logged 3 meals\n"
                        f"  higher_price: same as light_trial but the price is ${hi}\n"
                        "Give each as a number out of 100 (decimals allowed), plus a 90% range for light_trial.",
                   fields=["light_trial", "light_trial_low", "light_trial_high", "heavy_trial",
                           "trial_over", "higher_price"]))
    return qs


def question_prompt(q: dict) -> str:
    if q["kind"] in ("range", "fixed") and "fields" in q:
        return q["text"] + "\nReply as JSON with keys: " + ", ".join(q["fields"])
    return q["text"]


# ------------------------------------------------------------------ backends
MOCK = {   # a pretend AI: plausible expert-style answers, for offline testing
    "dwell:dashboard": (4, 12, 45), "dwell:log_photo": (8, 25, 75), "dwell:log_manual": (15, 50, 160),
    "dwell:meal_list": (3, 10, 35), "dwell:settings": (5, 18, 60), "dwell:paywall": (3, 10, 35),
    "next:dashboard": {"log_photo": 30, "log_manual": 20, "meal_list": 15, "settings": 5, "end": 30},
    "next:log_photo": {"dashboard": 55, "log_photo": 10, "meal_list": 12, "end": 23},
    "next:log_manual": {"dashboard": 55, "log_manual": 8, "meal_list": 10, "end": 27},
    "next:meal_list": {"dashboard": 45, "log_manual": 8, "log_photo": 12, "end": 35},
    "next:settings": {"paywall": 18, "dashboard": 47, "end": 35},
    "sessions": (1.2, 2.2, 4.0),
    "hours": {"5-9": 18, "9-12": 14, "12-15": 24, "15-18": 11, "18-22": 28, "22-5": 5},
    "retention": dict(day1=33, day1_low=20, day1_high=45, day7=12, day7_low=6, day7_high=20, day30=5),
    "subscriber_multiplier": (1.5, 2.5, 4.0),
    "post_trial": (10, 30, 60),
    "paywall": dict(light_trial=3, light_trial_low=1, light_trial_high=8, heavy_trial=10,
                    trial_over=6, higher_price=2),
}


def mock_answer(q: dict) -> dict:
    a = MOCK.get(q["id"])
    if a is None:          # a screen the mock doesn't know: neutral answer
        if q["kind"] == "counts":
            return {"counts": {o: 100 / len(q["options"]) for o in q["options"]}}
        return dict(zip(q["fields"], (5, 15, 45)))
    if q["kind"] == "counts":
        return {"counts": {o: a.get(o, 0) for o in q["options"]}}
    if isinstance(a, tuple):
        return dict(zip(q["fields"], a))
    return dict(a)


def json_from_text(t: str) -> dict:
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j < 0:
        raise ValueError("no JSON object in model output")
    return json.loads(t[i:j + 1])


class Asker:
    def __init__(self, backend: str, model: str, samples: int, cache_path: Path, context: str):
        self.backend, self.model, self.samples, self.context = backend, model, samples, context
        self.cache_path = cache_path
        self.cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
        self.stats = dict(cached=0, asked=0, failed=0, in_tok=0, out_tok=0)

    def key(self, q, s):
        h = hashlib.sha1((self.context + question_prompt(q)).encode()).hexdigest()[:16]
        model = self.model if self.backend != "mock" else "-"
        return f"{PROMPT_VERSION}:{self.backend}:{model}:{q['id']}:{h}:{s}"

    def todo(self, qs):
        n = 1 if self.backend == "mock" else self.samples
        return [(q, s) for q in qs for s in range(n) if self.key(q, s) not in self.cache]

    def estimate_usd(self, qs) -> float:
        if self.backend == "mock":
            return 0.0
        pin, pout = PRICES[next((k for k in PRICES if k in self.model), "sonnet")]
        per_in = (len(SYSTEM) + len(self.context)) / 4 + 200
        return len(self.todo(qs)) * (per_in * pin + 300 * pout) / 1e6

    def ask_all(self, qs) -> dict[str, list[dict]]:
        todo = self.todo(qs)
        self.stats["cached"] = len(qs) * (1 if self.backend == "mock" else self.samples) - len(todo)
        if todo:
            if self.backend == "mock":
                for q, s in todo:
                    self.cache[self.key(q, s)] = mock_answer(q)
                    self.stats["asked"] += 1
            elif self.backend == "anthropic":
                self._ask_llm(todo)
            else:
                raise ConfigError(f"unknown backend '{self.backend}' (mock | anthropic)")
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self.cache, indent=1))
        n = 1 if self.backend == "mock" else self.samples
        out = {}
        for q in qs:
            got = [self.cache[self.key(q, s)] for s in range(n) if self.key(q, s) in self.cache]
            if not got:
                raise ConfigError(f"no answer for question '{q['id']}' (all attempts failed)")
            out[q["id"]] = got
        return out

    def _ask_llm(self, todo):
        try:
            import anthropic
        except ImportError:
            raise ConfigError("pip install anthropic (needed for --backend anthropic)")
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise ConfigError("ANTHROPIC_API_KEY not set (needed for --backend anthropic)")
        client = anthropic.Anthropic()
        system = [{"type": "text", "text": SYSTEM + "\n\n" + self.context, "cache_control": {"type": "ephemeral"}}]

        def one(item):
            q, s = item
            err = None
            for attempt in range(3):
                try:
                    msg = client.messages.create(model=self.model, max_tokens=600, system=system,
                                                 messages=[{"role": "user", "content": question_prompt(q)}])
                    ans = json_from_text("".join(b.text for b in msg.content if getattr(b, "type", "") == "text"))
                    check_answer(q, ans)
                    return item, ans, msg.usage.input_tokens, msg.usage.output_tokens
                except Exception as e:                      # retry, then give up on this sample
                    err = e
                    time.sleep(2 ** attempt)
            print(f"  failed: {q['id']} sample {s}: {err}")
            return item, None, 0, 0

        with ThreadPoolExecutor(max_workers=6) as ex:
            for (q, s), ans, ti, to in ex.map(one, todo):
                if ans is None:
                    self.stats["failed"] += 1
                    continue
                self.cache[self.key(q, s)] = ans
                self.stats["asked"] += 1
                self.stats["in_tok"] += ti
                self.stats["out_tok"] += to


def check_answer(q, ans):
    if q["kind"] == "counts":
        c = ans.get("counts")
        if not isinstance(c, dict) or not set(c) <= set(q["options"]) or sum(float(v) for v in c.values()) <= 0:
            raise ValueError(f"bad counts: {ans}")
    else:
        for f in q["fields"]:
            if f.endswith("_low") or f.endswith("_high") or f == "day30":
                continue
            float(ans[f])


# ------------------------------------------------------------------ answers -> numbers
def med(answers, f, default=None):
    xs = [float(a[f]) for a in answers if a.get(f) is not None]
    return float(np.median(xs)) if xs else default


def spread(answers, f, lo, hi):
    """Range: the AI's own 90% range, widened if repeated samples disagree more."""
    ts = [float(a[f]) for a in answers if a.get(f) is not None]
    return min([lo] + ts), max([hi] + ts)


def num(value, low=None, high=None, note=None):
    d = {"value": round(float(value), 4)}
    if low is not None:
        d["low"], d["high"] = round(float(low), 4), round(float(high), 4)
    d["source"] = "llm"
    if note:
        d["note"] = note
    return d


def counts_to_probs(answers, options):
    acc = np.zeros(len(options))
    for a in answers:
        c = np.array([max(0.0, float(a["counts"].get(o, 0))) for o in options])
        if c.sum() > 0:
            acc += c / c.sum()
    acc /= max(1, len(answers))
    return {o: round(float(p), 4) for o, p in zip(options, acc)}


def apply_answers(rb: dict, ans: dict, schema, seed: int) -> tuple[dict, list[tuple]]:
    """Turn the AI's plain-unit answers into rulebook numbers. Returns (new rulebook, change list)."""
    new = copy.deepcopy(rb)
    changes = []

    def note(path, old, newv):
        changes.append((path, old, newv))

    for s, sp in new["screens"].items():
        a = ans[f"dwell:{s}"]
        lo, ty, hi = (med(a, "low_seconds"), med(a, "typical_seconds"), med(a, "high_seconds"))
        lo, hi = max(0.5, min(lo, ty)), max(hi, ty * 1.01)
        mu, sigma = math.log(ty), max(0.05, (math.log(hi) - math.log(lo)) / (2 * Z90))
        m, sd = lognormal_mean_sd(mu, sigma)
        tlo, thi = spread(a, "typical_seconds", ty, ty)
        old = val(sp["dwell"]["mean"])
        sp["dwell"]["mean"] = num(m, min(m * 0.5, tlo), max(m * 2, thi))
        sp["dwell"]["sd"] = num(sd)
        note(f"dwell mean {s} (s)", old, m)

    for frm, row in new["transitions"].items():
        old = dict(row["probs"])
        new["transitions"][frm] = {"probs": counts_to_probs(ans[f"next:{frm}"], list(old)), "source": "llm"}
        for to in old:
            note(f"next {frm} -> {to}", old[to], new["transitions"][frm]["probs"][to])

    u = new["usage"]
    a = ans["sessions"]
    old = val(u["sessions_per_active_day"])
    lo, hi = spread(a, "typical", med(a, "low"), med(a, "high"))
    u["sessions_per_active_day"] = num(max(1.0, med(a, "typical")), max(1.0, lo), max(1.01, hi))
    note("sessions per active day", old, val(u["sessions_per_active_day"]))
    blocks = list(u["hour_blocks"]["probs"])
    old = dict(u["hour_blocks"]["probs"])
    u["hour_blocks"] = {"probs": counts_to_probs(ans["hours"], blocks), "source": "llm"}
    for b in blocks:
        note(f"opens in {b}h", old[b], u["hour_blocks"]["probs"][b])

    r = new["retention"]
    a = ans["retention"]
    for k in ("day1", "day7"):
        old = val(r[k])
        v = med(a, k) / 100
        lo, hi = spread(a, k, med(a, f"{k}_low", v * 50), med(a, f"{k}_high", v * 150))   # out of 100
        r[k] = num(v, lo / 100, hi / 100)
        note(f"retention {k}", old, v)
    a = ans["subscriber_multiplier"]
    old = val(r["subscriber_multiplier"])
    lo, hi = spread(a, "typical", med(a, "low"), med(a, "high"))
    r["subscriber_multiplier"] = num(max(1.0, med(a, "typical")), max(1.0, lo), max(1.01, hi))
    note("subscriber return multiplier", old, val(r["subscriber_multiplier"]))
    a = ans["post_trial"]
    old = val(r["post_trial_multiplier"])
    lo, hi = spread(a, "typical", med(a, "low"), med(a, "high"))
    r["post_trial_multiplier"] = num(min(1, med(a, "typical") / 100), lo / 100, min(1, hi / 100))
    note("post-trial return multiplier", old, val(r["post_trial_multiplier"]))

    # paywall: people (and the AI) state population-average rates; the model needs
    # per-person terms. Convert with the attenuation factor for persona + taste spread.
    pw = new["paywall"]
    a = ans["paywall"]
    p = {k: med(a, k) / 100 for k in ("light_trial", "heavy_trial", "trial_over", "higher_price")}
    terms = PersonaTerms(new, schema, 2000, seed)
    k = attenuation(terms.spread_var(new))
    L = {key: logit(v) for key, v in p.items()}
    meals = (L["heavy_trial"] - L["light_trial"]) / (math.log1p(10) - math.log1p(1))
    const = L["light_trial"] - meals * math.log1p(1)
    blocked = L["trial_over"] - (const + meals * math.log1p(3))
    hi_price = next(q["hi_price"] for q in build_questions(rb) if q["id"] == "paywall")
    price = (L["higher_price"] - L["light_trial"]) / math.log(hi_price / float(rb.get("reference_price", rb["price"])))
    lo_c = logit(med(a, "light_trial_low", p["light_trial"] * 50) / 100) - meals * math.log1p(1)
    hi_c = logit(med(a, "light_trial_high", p["light_trial"] * 200) / 100) - meals * math.log1p(1)
    vals = {"constant": (const * k, lo_c * k, hi_c * k),
            "meals_effect": (np.clip(meals * k, -0.5, 1.5), None, None),
            "blocked_effect": (np.clip(blocked * k, -2, 3), None, None),
            "price_coef": (np.clip(price * k, -6, 0), None, None)}
    for name, (v, lo, hi) in vals.items():
        old = val(pw[name])
        if lo is None:
            lo, hi = v - 0.8, v + 0.8
        pw[name] = num(v, min(lo, hi), max(lo, hi))
        note(f"paywall {name}", old, v)
    pw["note"] = (f"AI rates per 100 showings: {p}; converted to per-person terms with "
                  f"attenuation {k:.2f} (persona + taste spread)")
    target = {d: val(new["retention"][d]) for d in ("day1", "day7")}
    match_retention(new, schema, seed, target)
    for i, (path, old, _) in enumerate(changes):
        if path.startswith("retention day"):
            changes[i] = (path + " (base)", old, val(new["retention"][path.split()[-1]]))
    return new, changes


def match_retention(rb, schema, seed, target: dict, rounds: int = 4):
    """The AI states OVERALL retention (everyone who installed). The rulebook's day1/day7
    are the base curve before the subscriber boost and the trial-end drop. Simulate,
    compare, rescale the base curve; a few rounds converge."""
    r = rb["retention"]
    for _ in range(rounds):
        users = new_users(3000, 21, seed, install_days=7)
        m = metrics(EventLog.from_rows(AppSim(rb, schema).simulate(users, seed=seed), 21 * 86400))
        for k in ("day1", "day7"):
            got = m[f"{k}_retention"]
            if got > 0:
                f = target[k] / got
                r[k]["value"] = round(min(0.95, r[k]["value"] * f), 4)
                r[k]["low"] = round(min(0.95, r[k]["low"] * f), 4)
                r[k]["high"] = round(min(0.98, r[k]["high"] * f), 4)
    r["note"] = (f"day1/day7 are the base curve; set so overall retention matches the AI's "
                 f"{target['day1']:.0%} / {target['day7']:.0%}")


# ------------------------------------------------------------------ sanity check
def sanity_check(rb, schema, known: dict, seed: int):
    users = new_users(3000, 30, seed, install_days=10)
    rows = AppSim(rb, schema).simulate(users, seed=seed)
    m = metrics(EventLog.from_rows(rows, 30 * 86400))
    print("\nsanity check: AI rulebook vs numbers you already know")
    print(f"  {'metric':<26}{'AI rulebook':>12}{'known':>10}  verdict")
    bad = 0
    for k, v in known.items():
        if k not in m:
            print(f"  {k:<26}  (unknown metric; choose from {', '.join(x for x in m if x != 'users')})")
            continue
        ratio = m[k] / v if v else float("inf")
        ok = 1 / 1.5 <= ratio <= 1.5
        bad += not ok
        print(f"  {k:<26}{fmt_metric(k, m[k]):>12}{fmt_metric(k, v):>10}  "
              f"{'close' if ok else 'OFF by %.1fx' % (ratio if ratio > 1 else 1 / ratio)}")
    if bad:
        print("  -> the AI is off on numbers you know; trust its other numbers less "
              "(calibrate.py will correct them once you have an event log)")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--app", default=str(ROOT / "config/apps/caloriepeek.yaml"))
    ap.add_argument("--config", default=str(ROOT / "config"))
    ap.add_argument("--backend", default="mock", help="mock (free pretend AI) | anthropic (real Claude)")
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--samples", type=int, default=3, help="ask each question N times; spread = uncertainty")
    ap.add_argument("--budget-usd", type=float, default=2.0)
    ap.add_argument("--known", action="append", default=[], help="metric=value you already know, e.g. day7_retention=0.09")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="default: <app>.ai.yaml next to the input")
    a = ap.parse_args()

    app_path = Path(a.app)
    out = Path(a.out) if a.out else app_path.with_name(app_path.stem.replace(".calibrated", "") + ".ai.yaml")
    try:
        rb = load_rulebook(app_path)
        schema = load_schema(Path(a.config))
        qs = build_questions(rb)
        asker = Asker(a.backend, a.model, a.samples, ROOT / "cache/llm_priors.json", app_context(rb))
        usd = asker.estimate_usd(qs)
        print(f"AI fill-in: backend={a.backend}" + (f" model={a.model} samples={a.samples}" if a.backend != "mock" else "")
              + f"; {len(qs)} questions, {len(asker.todo(qs))} to ask, est. ${usd:.2f} (budget ${a.budget_usd:.2f})")
        if usd > a.budget_usd:
            raise SystemExit(f"estimated cost ${usd:.2f} exceeds --budget-usd {a.budget_usd:.2f}")
        answers = asker.ask_all(qs)
        print(f"  stats: {asker.stats}")
        new, changes = apply_answers(rb, answers, schema, a.seed)
        known = {k: float(v) for k, v in (x.split("=", 1) for x in a.known)}
    except ConfigError as e:
        raise SystemExit(f"CONFIG ERROR: {e}")

    save_rulebook(new, out, header=f"""# =====================================================================
# AI-FILLED RULEBOOK (step 1 of 2). Written by llm_priors.py from {app_path.name}
#   backend: {a.backend}{'' if a.backend == 'mock' else f', model {a.model}, {a.samples} samples per question'}
# Numbers marked `source: llm` came from the AI's answers, once. Simulations
# read this file without calling the AI again. Next: fix it with real data:
#   python calibrate.py --app {out.name} --events <your_event_log.csv>
# =====================================================================""")
    print(f"\n{'number':<34}{'before':>10}{'AI':>10}")
    for path, old, newv in changes:
        print(f"  {path:<32}{old:>10.3g}{newv:>10.3g}")
    print(f"\nwrote {out}")
    if known:
        sanity_check(new, schema, known, a.seed)


if __name__ == "__main__":
    main()
