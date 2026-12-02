#!/usr/bin/env python3
"""A/B benchmark: predict what a change does, then score against real randomized tests.

    python ab_bench.py                                    # free stand-in AI (pipeline check)
    python ab_bench.py --backend anthropic --budget-usd 2

For each public A/B test in config/benchmarks/ab_tests.yaml (real users, randomly split),
we hide the treatment group and predict its results, overall and for each customer group
known before the test, three ways:
  no_change   "the change does nothing": the control group's real rate
  ai_only     Claude predicts both versions from the description alone (no data)
  humansim    Claude is given the REAL control-group rate of each group (what humansim
              calibrates on) and predicts how the change moves it
The main score is the EFFECT error: how far the predicted change (treatment minus control)
is from the real change, in points (out of 100 people). Also: did it get the direction right
where the real effect is clear?

Writes output/ab/ab_bench.md and ab_bench.csv. Downloads the test data once to data/ab/.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.request
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from humansim.catalog import ConfigError  # noqa: E402
from humansim.survey import AI, qhash  # noqa: E402

METHODS = ["no_change", "ai_only", "humansim"]
NAMES = {"no_change": "Assume no change", "ai_only": "AI alone (no data)",
         "humansim": "humansim (AI + real control data)"}
Z = 1.645

AI_ONLY_SYSTEM = """You predict the results of A/B tests on real products. You get a product, the current
version (control), a change, a metric and some customer groups. For EACH group estimate the metric under the
control and under the change, as percents, using what you know about how people behave. Be realistic: most
changes move metrics by small amounts, and groups differ. If you remember the published results of this
specific experiment, set "memory" to true (still give your estimate).
Percents are plain numbers (12.5, not "12.5%"). Use the group names exactly as given.
Reply with ONLY JSON: {"groups": {"<group>": {"control": 12.5, "change": 13.0}}, "memory": false}"""

HUMANSIM_SYSTEM = """You predict the results of A/B tests on real products. You get a product, the current
version (control), a change, a metric and some customer groups, WITH each group's real measured result under
the control. For EACH group estimate the metric under the change, as a percent, using what you know about
how people behave and how this kind of change affects different customers. Be realistic: most changes move
metrics by small amounts, and groups can react differently. If you remember the published results of this
specific experiment, set "memory" to true (still give your estimate).
Percents are plain numbers (12.5, not "12.5%"). Use the group names exactly as given.
Reply with ONLY JSON: {"groups": {"<group>": 13.0}, "memory": false}"""


def fetch(t: dict) -> pd.DataFrame:
    path = ROOT / t["save"]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {t['name']} -> {path}")
        req = urllib.request.Request(t["url"], headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            path.write_bytes(r.read())
    return pd.read_csv(path)


def groups_of(df: pd.DataFrame, t: dict) -> list[tuple[str, str, pd.Series]]:
    """(dimension, group label, row mask) for 'everyone' and each pre-test segment value."""
    out = [("overall", "everyone", pd.Series(True, index=df.index))]
    for col, labels in (t.get("segments") or {}).items():
        if col not in df:
            raise ConfigError(f"{t['name']}: segment column '{col}' not in data")
        for v, lab in labels.items():
            m = df[col].astype(str) == str(v)
            if m.sum():
                out.append((col, lab, m))
    return out


def rate(s: pd.Series) -> float:
    return float(s.astype(float).mean())


FAILED = []
UNMATCHED = {"ai_only": 0, "humansim": 0}


def call_json(ai: AI, system: str, user: str, max_tokens: int) -> dict:
    """One call that must come back as structured data. Claude is made to answer through a
    tool ("answer"), so the reply is a JSON object, never prose. If the tool call is
    refused, falls back to plain text + JSON parsing. Retries twice; on failure returns {}
    and logs the raw reply to cache/ab_failures.txt."""
    import time
    from humansim.survey import json_from_text
    tool = {"name": "answer", "description": "Give your prediction in the requested JSON shape.",
            "input_schema": {"type": "object", "properties": {
                "groups": {"type": "object", "description": "one entry per group name, exactly as given"},
                "memory": {"type": "boolean"}}, "required": ["groups"]}}
    last = ""
    for attempt in range(3):
        try:
            kw = dict(model=ai.model, max_tokens=max_tokens, system=system,
                      messages=[{"role": "user", "content": user + "\n\nAnswer by calling the answer tool."}])
            if attempt < 2:
                kw.update(tools=[tool], tool_choice={"type": "tool", "name": "answer"})
            msg = ai._client().messages.create(**kw)
            ai.stats["calls"] += 1
            ai.stats["in_tok"] += msg.usage.input_tokens
            ai.stats["out_tok"] += msg.usage.output_tokens
            for b in msg.content:
                if getattr(b, "type", "") == "tool_use" and isinstance(b.input, dict):
                    inp = b.input
                    if not inp.get("groups"):                # sometimes wrapped: {"json": "{...}"}
                        for v in inp.values():
                            if isinstance(v, str) and "{" in v:
                                try:
                                    inp = json_from_text(v.replace("%", "")); break
                                except ValueError:
                                    pass
                    if isinstance(inp, dict) and inp.get("groups"):
                        return inp
            last = "".join(getattr(b, "text", "") or json.dumps(getattr(b, "input", "")) for b in msg.content)
            return json_from_text(last.replace("%", ""))
        except Exception as e:                       # noqa: BLE001 - log and retry
            last = f"{last}\n[error: {e}]"
            time.sleep(2 ** attempt)
    FAILED.append(last[-2000:])
    return {}


def ask(ai: AI, cache: dict, system: str, payload: dict, tag: str) -> dict:
    key = qhash("ab4", tag, ai.model, json.dumps(payload, sort_keys=True))
    if key not in cache:
        user = json.dumps(payload, indent=1)
        ai._charge(ai.usd(1, (len(system) + len(user)) / 4, 60 * len(payload["groups"]) + 50), f"A/B {tag}")
        got = call_json(ai, system, user, 150 * len(payload["groups"]) + 300)
        if not got:
            return {}                                # don't cache failures
        cache[key] = got
    return cache[key]


def _norm(x: str) -> str:
    return "".join(ch for ch in str(x).lower() if ch.isalnum())


def match_groups(got: dict, labels: list[str]) -> tuple[dict, int]:
    """Map our group labels to the AI's keys: exact, then ignoring case and punctuation,
    then closest spelling (difflib >= 0.8), then by position if the counts agree.
    Returns ({label: value}, number of labels left unmatched)."""
    import difflib
    got = dict(got or {})
    out, left = {}, list(labels)
    keys = list(got)
    for lab in list(left):
        if lab in got:
            out[lab] = got[lab]; keys.remove(lab); left.remove(lab)
    nk = {_norm(k): k for k in keys}
    for lab in list(left):
        k = nk.get(_norm(lab))
        if k is not None and k in keys:
            out[lab] = got[k]; keys.remove(k); left.remove(lab)
    for lab in list(left):
        best = difflib.get_close_matches(_norm(lab), [_norm(k) for k in keys], n=1, cutoff=0.8)
        if best:
            k = next(k for k in keys if _norm(k) == best[0])
            out[lab] = got[k]; keys.remove(k); left.remove(lab)
    if left and len(left) == len(keys):                  # same count left: trust the order
        for lab, k in zip(left, keys):
            out[lab] = got[k]
        left = []
    return out, len(left)


def pct(v) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return min(max(x, 0.0), 100.0) / 100.0


def run(a):
    cfg = yaml.safe_load((ROOT / a.tests).read_text())
    ai = AI(a.backend, a.model, ROOT / "cache")
    ai.budget = a.budget_usd
    cache_path = ROOT / "cache/ab_llm.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    rows, memory = [], {}
    for tid, t in cfg["tests"].items():
        if a.only and tid not in a.only:
            continue
        df = fetch(t)
        ctrl = df[t["arm_col"]].astype(str) == str(t["control"]["value"])
        G = groups_of(df, t)
        dims = sorted({d for d, _, _ in G}, key=lambda d: (d != "overall", d))
        for arm, arm_desc in t["arms"].items():
            trt = df[t["arm_col"]].astype(str) == str(arm)
            for metric, mdesc in t["metrics"].items():
                for dim in dims:
                    gs = [(lab, m) for d, lab, m in G if d == dim]
                    real_c = {lab: rate(df.loc[ctrl & m, metric]) for lab, m in gs}
                    base = dict(product=t["product"], control=t["control"]["desc"], change=arm_desc,
                                metric=mdesc)
                    if a.named:                          # old behaviour: tells the AI which famous test it is
                        base["test"] = t["name"]
                    if ai.backend == "mock":
                        got_a, got_h = {}, {}
                    else:
                        got_a = ask(ai, cache, AI_ONLY_SYSTEM, dict(base, groups=[lab for lab, _ in gs]), "ai_only")
                        got_h = ask(ai, cache, HUMANSIM_SYSTEM,
                                    dict(base, groups={lab: f"{100 * real_c[lab]:.1f}% under the control"
                                                       for lab, _ in gs}), "humansim")
                        memory[(tid, "ai_only")] = memory.get((tid, "ai_only"), False) or bool(got_a.get("memory"))
                        memory[(tid, "humansim")] = memory.get((tid, "humansim"), False) or bool(got_h.get("memory"))
                    labels = [lab for lab, _ in gs]
                    ma, miss_a = match_groups(got_a.get("groups"), labels)
                    mh, miss_h = match_groups(got_h.get("groups"), labels)
                    if ai.backend != "mock":
                        UNMATCHED["ai_only"] += miss_a; UNMATCHED["humansim"] += miss_h
                    for lab, m in gs:
                        yc, yt = df.loc[ctrl & m, metric].astype(float), df.loc[trt & m, metric].astype(float)
                        c, tr = yc.mean(), yt.mean()
                        se = math.sqrt(c * (1 - c) / max(len(yc), 1) + tr * (1 - tr) / max(len(yt), 1))
                        ga = ma.get(lab) if isinstance(ma.get(lab), dict) else {}
                        ac, at = pct(ga.get("control")), pct(ga.get("change"))
                        ht = pct(mh.get(lab)) if not isinstance(mh.get(lab), dict) else None
                        if ai.backend == "mock":             # stand-in: "no change" so the pipeline runs
                            ac, at, ht = c, c, c
                        ok_a = ac is not None and at is not None
                        pred_eff = {"no_change": 0.0,
                                    "ai_only": (at - ac) if ok_a else None,
                                    "humansim": (ht - c) if ht is not None else None}
                        pred_t = {"no_change": c, "ai_only": at if ok_a else None, "humansim": ht}
                        rows.append(dict(test=tid, arm=arm, metric=metric, dim=dim, group=lab,
                                         n_control=len(yc), n_change=len(yt), control=c, change=tr,
                                         effect=tr - c, se=se, ai_control=ac,
                                         **{f"eff_{k}": v for k, v in pred_eff.items()},
                                         **{f"lvl_{k}": v for k, v in pred_t.items()}))
        cache_path.parent.mkdir(exist_ok=True)
        cache_path.write_text(json.dumps(cache))
    R = pd.DataFrame(rows)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    R.to_csv(out / "ab_bench.csv", index=False)
    report(R, a, ai, memory, out / "ab_bench.md")


def summary(R: pd.DataFrame) -> dict:
    """Scored only on rows where every method has a prediction, so methods are compared fairly."""
    s = {"_missing": {k: int(R[f"eff_{k}"].isna().sum()) for k in METHODS}}
    R = R.dropna(subset=[f"eff_{k}" for k in METHODS])
    if R.empty:
        return dict(s, _n=0, _clear=0, _floor=float("nan"),
                    **{k: dict(effect=float("nan"), level=float("nan"), direction=float("nan")) for k in METHODS})
    clear = (R.effect.abs() > Z * R.se)
    for k in METHODS:
        err = (R[f"eff_{k}"] - R.effect).abs() * 100
        lvl = (R[f"lvl_{k}"] - R.change).abs() * 100
        sign = (pd.Series(R[f"eff_{k}"]).apply(lambda v: (v > 0) - (v < 0)) ==
                R.effect.apply(lambda v: (v > 0) - (v < 0)))
        s[k] = dict(effect=err.mean(), level=lvl.mean(),
                    direction=float(sign[clear].mean()) if clear.any() else float("nan"))
    s["_floor"] = float((R.se * 100 * 0.798).mean())
    s["_n"], s["_clear"] = len(R), int(clear.sum())
    return s


def report(R: pd.DataFrame, a, ai: AI, memory: dict, path: Path):
    model = "free stand-in AI (mock): AI rows are placeholders" if a.backend == "mock" else a.model
    model += "; " + ("test names SHOWN to the AI (--named)" if a.named else
                     "blind mode: the AI is not told which test it is")
    L = ["# A/B benchmark: predicting what a change does\n",
         f"AI: {model}. Each row is one (test, change, metric, customer group). "
         "**Effect error** = how far the predicted change is from the real change, in points (out of 100 people). "
         "**Level error** = how far the predicted rate under the change is from the real one. "
         "**Direction** = share of clear real effects (beyond the 90% noise band) where the predicted change "
         "points the same way (\"assume no change\" never gets credit: it predicts zero).\n"]
    def table(S, title):
        L.extend([f"## {title}\n",
                  f"{S['_n']} rows scored (every method has a prediction), {S['_clear']} with a clear real effect. "
                  + (f"Left out for a missing AI prediction: {S['_missing']['ai_only']} (AI alone), "
                     f"{S['_missing']['humansim']} (humansim). " if any(S['_missing'].values()) else "") +
                  f"Noise floor (a perfect predictor would still miss by about): {S['_floor']:.2f} points.\n",
                  "| method | effect error (points) | level error (points) | direction right |",
                  "|---|---|---|---|"])
        for k in METHODS:
            d = S[k]["direction"]
            L.append(f"| {NAMES[k]} | **{S[k]['effect']:.2f}** | {S[k]['level']:.2f} | "
                     f"{'-' if k == 'no_change' or d != d else f'{100 * d:.0f}%'} |")
        L.append("")
    # every test counts equally (one test with many groups shouldn't dominate)
    per = {tid: summary(g) for tid, g in R.groupby("test", sort=False)}
    S = summary(R)
    for k in METHODS:
        for f in ("effect", "level"):
            S[k][f] = sum(p[k][f] for p in per.values()) / len(per)
    S["_floor"] = sum(p["_floor"] for p in per.values()) / len(per)
    table(S, f"All tests (average of {len(per)} tests, each counted equally)")
    for tid, g in R.groupby("test", sort=False):
        table(summary(g), f"{tid}")
        L += ["| change | metric | group | control | real change | predicted: AI alone | predicted: humansim |",
              "|---|---|---|---|---|---|---|"]
        for _, r in g.iterrows():
            f = lambda v: "missing" if pd.isna(v) else f"{100 * v:+.1f}"
            L.append(f"| {r.arm} | {r.metric} | {r.group} | {100 * r.control:.1f}% | {100 * r.effect:+.1f} | "
                     f"{f(r.eff_ai_only)} | {f(r.eff_humansim)} |")
        L.append("")
    mem = [f"{t} ({m})" for (t, m), v in memory.items() if v]
    if any(UNMATCHED.values()):
        L.append(f"Groups the AI answered under a name we couldn't match: {UNMATCHED['ai_only']} (AI alone), "
                 f"{UNMATCHED['humansim']} (humansim).\n")
    if FAILED:
        (ROOT / "cache/ab_failures.txt").write_text("\n\n=====\n\n".join(FAILED))
        L.append(f"**{len(FAILED)} AI calls failed** (those predictions fall back to \"no change\"); "
                 "raw replies in cache/ab_failures.txt.\n")
    L += ["## Caveats\n",
          "- These are famous public datasets. If the AI remembers the published result, the AI rows "
          "overstate what it would do on a brand-new test. " +
          (f"The AI said it remembered: {', '.join(mem)}." if mem else
           ("The AI did not say it remembered any of them." if a.backend != "mock" else "")),
          "- Few tests, so treat this as a first number, not a measurement. Add more tests in "
          "config/benchmarks/ab_tests.yaml.",
          "- Segment rows overlap (the same customer is in several groups), so they aren't independent."]
    if ai.backend != "mock":
        L.append(f"- AI calls: about ${ai.spent_est:.2f} estimated.")
    path.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\noutputs in {path.parent}/ab_bench.md and ab_bench.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", default="config/benchmarks/ab_tests.yaml")
    ap.add_argument("--only", nargs="*", help="test ids to run (default all)")
    ap.add_argument("--backend", default="mock", choices=["mock", "anthropic"])
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--budget-usd", type=float, default=2.0)
    ap.add_argument("--out", default="output/ab")
    ap.add_argument("--named", action="store_true",
                    help="tell the AI each test's real name (off by default: blind mode, so it can't just recall it)")
    a = ap.parse_args()
    try:
        run(a)
    except ConfigError as e:
        raise SystemExit(f"CONFIG ERROR: {e}")


if __name__ == "__main__":
    main()
