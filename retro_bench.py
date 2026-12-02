#!/usr/bin/env python3
"""Retro benchmark: predict a survey year we hide, then score against what people really answered.

    python retro_bench.py                                   # free stand-in AI (pipeline check)
    python retro_bench.py --backend anthropic --budget-usd 3
    python retro_bench.py --election output/surveys/<name>_answers.csv   # + election vs polls

Hides GSS 2024 and predicts up to 40 of its questions using only 2018-2022, five ways:
  last_wave      the 2022 answers, unchanged ("nothing changed since last time")
  humansim_real  past answers re-weighted to today's people (Census 2024 mix of age x education,
                 party from past GSS): what survey mode does when a real survey asked the question
  ai_only        Claude guesses the 2024 national split in one go
  humansim_ai    Claude answers for each age x education x party group, weighted the same way:
                 survey mode for a brand-new question
  no_info        every answer equally likely (the floor)
Writes output/retro/retro_bench.md and retro_bench.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from humansim.catalog import ConfigError  # noqa: E402
from humansim.populace import read_gss  # noqa: E402
from humansim.survey import AI, json_from_text, normalize, qhash  # noqa: E402

METHODS = ["last_wave", "humansim_real", "ai_only", "humansim_ai", "ai_anchored", "ai_anchored_shrunk", "no_info"]
NAMES = {"last_wave": "Last wave (2022 as-is)", "humansim_real": "humansim, real past answers",
         "ai_only": "AI alone", "humansim_ai": "humansim, AI per group",
         "ai_anchored": "AI per group, anchored to AI alone",
         "ai_anchored_shrunk": "AI per group, anchored + gaps halved", "no_info": "No information"}
GROUP_METHODS = ["humansim_ai", "ai_anchored", "ai_anchored_shrunk"]
AGE3 = {"18-24": "18-34", "25-34": "18-34", "35-44": "35-54", "45-54": "35-54", "55-64": "55+", "65-74": "55+",
        "75+": "55+"}
EDU3 = {"Less than high school": "HS or less", "High school": "HS or less", "Some college/associate": "Some college",
        "Bachelor's": "BA or more", "Graduate degree": "BA or more"}
PARTY3 = {"Democrat-leaning": "Democrat", "Republican-leaning": "Republican", "Independent": "Independent",
          "Other party": "Independent"}
AI_ONLY_SYSTEM = """You estimate how US adults answer survey questions. Give realistic national percentages for the
year asked, based on everything you know about American public opinion and how it changes. If you happen to
remember the exact published result for that year, say so in "memory" (true/false) but still give your estimate.
Reply with ONLY JSON: {"shares": {"<option>": percent, ...}, "memory": false}"""


def shares(df: pd.DataFrame, col: str, opts: list[str]) -> dict:
    s = df.groupby(col)["_w"].sum().reindex(opts).fillna(0)
    return (s / s.sum()).to_dict() if s.sum() > 0 else {o: 1 / len(opts) for o in opts}


def tvd(p: dict, q: dict) -> float:
    """Half the summed gaps, in points: how many people out of 100 would have to change answer."""
    return 50 * sum(abs(p.get(k, 0) - q.get(k, 0)) for k in set(p) | set(q))


def prep(G: pd.DataFrame) -> pd.DataFrame:
    G = G.copy()
    G["age3"] = G["age_band"].map(AGE3)
    G["edu3"] = G["education"].map(EDU3)
    G["party3"] = G["partyid3"].map(PARTY3)
    return G


def cell_weights(G_train: pd.DataFrame, persons: Path | None, G_test: pd.DataFrame, log) -> pd.Series:
    """Today's mix of age3 x edu3 x party3: age x education from the Census (POPULACE), party within each
    age x education cell from the training years (never from the hidden year's answers)."""
    if persons and persons.exists():
        P = pd.read_parquet(persons, columns=["age_band", "education"])
        ae = (P.assign(age3=P.age_band.map(AGE3), edu3=P.education.map(EDU3))
              .groupby(["age3", "edu3"]).size())
        log(f"  today's age x education mix: Census 2024 (POPULACE, {len(P):,} people)")
    else:
        ae = G_test.groupby(["age3", "edu3"])["_w"].sum()
        log("  today's age x education mix: demographics of the hidden year (POPULACE not found)")
    ae = ae / ae.sum()
    pa = G_train.dropna(subset=["party3"]).groupby(["age3", "edu3", "party3"])["_w"].sum()
    pa = pa / pa.groupby(level=[0, 1]).transform("sum")
    w = (pa * ae.reindex(pa.droplevel(2).index).to_numpy()).dropna()
    return w / w.sum()


def restrat(G_train: pd.DataFrame, col: str, opts: list[str], w_cell: pd.Series, by: str | None = None) -> dict:
    """Mix each cell's past answers with today's cell weights (cells with no data borrow the overall mix)."""
    D = G_train.dropna(subset=[col, "age3", "edu3", "party3"])
    overall = shares(D, col, opts)
    tab = D.groupby(["age3", "edu3", "party3", col])["_w"].sum().unstack(col).reindex(columns=opts).fillna(0)
    out = {}
    for key, wt in w_cell.items():
        row = tab.loc[key] if key in tab.index else None
        dist = (row / row.sum()).to_dict() if row is not None and row.sum() > 0 else overall
        grp = "all" if by is None else dict(zip(["age3", "edu3", "party3"], key))[by]
        acc = out.setdefault(grp, {o: 0.0 for o in opts})
        for o in opts:
            acc[o] += wt * dist[o]
    return {g: {o: v / sum(d.values()) for o, v in d.items()} for g, d in out.items()}


def mix_groups(dists: dict, w_cell: pd.Series, opts, by: str | None = None) -> dict:
    out = {}
    for key, wt in w_cell.items():
        gid = "|".join(key)
        if gid not in dists:
            continue
        grp = "all" if by is None else dict(zip(["age3", "edu3", "party3"], key))[by]
        acc = out.setdefault(grp, {o: 0.0 for o in opts})
        for o in opts:
            acc[o] += wt * dists[gid].get(o, 0)
    return {g: {o: v / sum(d.values()) for o, v in d.items()} for g, d in out.items() if sum(d.values()) > 0}


def anchor(dists: dict, w_cell: pd.Series, target: dict, opts, iters: int = 30) -> dict:
    """Keep the AI's differences between groups but make them add up to the national target:
    scale every group's share of each answer by target/current, renormalize each group, repeat (raking)."""
    D = {g: dict(d) for g, d in dists.items()}
    for _ in range(iters):
        nat = mix_groups(D, w_cell, opts)["all"]
        f = {o: (target[o] / nat[o]) if nat[o] > 0 else 1.0 for o in opts}
        for g, d in D.items():
            x = {o: d.get(o, 0) * f[o] for o in opts}
            t = sum(x.values()) or 1
            D[g] = {o: v / t for o, v in x.items()}
    return D


def shrink(dists: dict, target: dict, k: float, opts) -> dict:
    """Move every group k of the way toward the national answer (national total unchanged)."""
    return {g: {o: (1 - k) * d.get(o, 0) + k * target[o] for o in opts} for g, d in dists.items()}


def ai_only(ai: AI, cache: dict, label: str, opts: list[str], year: int) -> tuple[dict, bool]:
    if ai.backend == "mock":
        return {o: 1 / len(opts) for o in opts}, False
    key = qhash("retro1", ai.model, label, opts, year)
    if key not in cache:
        user = (f"YEAR: {year}\nQUESTION (General Social Survey): {label}\nOPTIONS: {json.dumps(opts)}\n"
                "What percent of US adults gave each answer that year?")
        ai._charge(ai.usd(1, (len(AI_ONLY_SYSTEM) + len(user)) / 4, 200), "AI-only estimate")
        cache[key] = ai._call(AI_ONLY_SYSTEM, user, 400)
    got = cache[key] or {}
    d = normalize(got.get("shares"), opts) or {o: 1 / len(opts) for o in opts}
    return d, bool(got.get("memory"))


def describe(key) -> str:
    a, e, p = key
    edu = {"HS or less": "high school or less", "Some college": "some college",
           "BA or more": "a bachelor's degree or more"}[e]
    return f"US adults aged {a}, with {edu}, who lean {p}" if p != "Independent" else \
        f"US adults aged {a}, with {edu}, politically independent"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-year", type=int, default=2024)
    ap.add_argument("--train-years", type=int, nargs="+", default=[2018, 2021, 2022])
    ap.add_argument("--questions", type=int, default=40)
    ap.add_argument("--min-n", type=int, default=400)
    ap.add_argument("--backend", default="mock")
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--budget-usd", type=float, default=3.0)
    ap.add_argument("--raw", default=str(ROOT / "data/raw"))
    ap.add_argument("--persons", default=str(ROOT / "data/populace/persons.parquet"))
    ap.add_argument("--election", help="a survey's _answers.csv to compare with the polls in config/benchmarks/polls.yaml")
    ap.add_argument("--polls", default=str(ROOT / "config/benchmarks/polls.yaml"))
    ap.add_argument("--out", default=str(ROOT / "output/retro"))
    ap.add_argument("--shrink", type=float, default=0.5, help="share of each group gap removed in ai_anchored_shrunk")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    try:
        run(a)
    except ConfigError as e:
        raise SystemExit(f"ERROR: {e}")


def run(a):
    log = print
    cfg = yaml.safe_load(open(ROOT / "config/populace/sources.yaml"))["sources"]["gss"]
    rng = np.random.default_rng(a.seed)
    if a.test_year in a.train_years:
        raise ConfigError("the test year must not be a training year")
    log(f"reading GSS: training {a.train_years}, hidden {a.test_year} ...")
    G_tr, labels, _ = read_gss(Path(a.raw), dict(cfg, years=a.train_years), rng, log=lambda *x: None)
    G_te, _, _ = read_gss(Path(a.raw), dict(cfg, years=[a.test_year]), rng, log=lambda *x: None)
    G_tr, G_te = prep(G_tr), prep(G_te)
    last_year = max(a.train_years)
    G_last, _, _ = read_gss(Path(a.raw), dict(cfg, years=[last_year]), rng, log=lambda *x: None)
    G_last = prep(G_last)

    # questions: asked in the hidden year and before, 2-7 answers
    Q = []
    for c in cfg["core"] + cfg["items"]:
        if c not in G_te or c not in G_tr or c in ("partyid",):
            continue
        n_te, n_tr = int(G_te[c].notna().sum()), int(G_last[c].notna().sum())
        cnt = G_te.groupby(c)["_w"].sum()
        opts = [o for o in cnt.index if cnt[o] / cnt.sum() >= 0.01]
        if n_te >= a.min_n and n_tr >= a.min_n and 2 <= len(opts) <= 7:
            Q.append((c, opts))
    Q = Q[: a.questions]
    if not Q:
        raise ConfigError(f"no GSS question has {a.min_n}+ answers in both {last_year} and {a.test_year}")
    log(f"{len(Q)} questions; predicting {a.test_year} five ways")

    w_cell = cell_weights(G_last, Path(a.persons), G_te, log)
    ai = AI(a.backend, a.model, ROOT / "cache")
    ai.budget = a.budget_usd
    cache_path = ROOT / "cache/retro_llm.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}

    rows, party_rows, memo = [], [], 0
    for i, (c, opts) in enumerate(Q, 1):
        label = labels.get(c, c)
        T = G_te[G_te[c].isin(opts)]
        truth = shares(T, c, opts)
        pred = {"last_wave": shares(G_last[G_last[c].isin(opts)], c, opts),
                "humansim_real": restrat(G_last[G_last[c].isin(opts)], c, opts, w_cell)["all"],
                "no_info": {o: 1 / len(opts) for o in opts}}
        pred["ai_only"], mem = ai_only(ai, cache, label, opts, a.test_year)
        memo += mem
        q = dict(question=f"(General Social Survey, {a.test_year}) {label}", options=opts)
        gd = ai.answer_groups(q, {"|".join(k): describe(k) for k in w_cell.index}, use_real=False)
        pred["humansim_ai"] = mix_groups(gd, w_cell, opts)["all"]
        ga = anchor(gd, w_cell, pred["ai_only"], opts)
        gs = shrink(ga, pred["ai_only"], a.shrink, opts)
        pred["ai_anchored"] = mix_groups(ga, w_cell, opts)["all"]
        pred["ai_anchored_shrunk"] = mix_groups(gs, w_cell, opts)["all"]
        err = {m: tvd(pred[m], truth) for m in METHODS}
        rows.append(dict(question=c, label=label, n=len(T), options=len(opts), **{m: round(err[m], 2) for m in METHODS},
                         truth=json.dumps({o: round(truth[o], 3) for o in opts})))
        # party splits
        tp = {p: shares(T[T.party3 == p], c, opts) for p in ("Democrat", "Independent", "Republican")}
        pr = {"last_wave": {p: shares(G_last[(G_last.party3 == p) & G_last[c].isin(opts)], c, opts) for p in tp},
              "humansim_real": restrat(G_last[G_last[c].isin(opts)], c, opts, w_cell, by="party3"),
              "humansim_ai": mix_groups(gd, w_cell, opts, by="party3"),
              "ai_anchored": mix_groups(ga, w_cell, opts, by="party3"),
              "ai_anchored_shrunk": mix_groups(gs, w_cell, opts, by="party3"),
              "ai_only_flat": {p: pred["ai_only"] for p in tp}}
        for m, d in pr.items():
            for p in tp:
                if p in d:
                    party_rows.append(dict(question=c, method=m, party=p, err=tvd(d[p], tp[p])))
        log(f"  [{i}/{len(Q)}] {c:9s} " + "  ".join(f"{m} {err[m]:4.1f}" for m in METHODS if m in
                                                     ("last_wave", "humansim_real", "ai_only", "humansim_ai")))
        cache_path.write_text(json.dumps(cache))

    R = pd.DataFrame(rows)
    PR = pd.DataFrame(party_rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    R.to_csv(out / "retro_bench.csv", index=False)
    elec = election(Path(a.election), Path(a.polls)) if a.election else None
    report(R, PR, a, ai, memo, elec, out / "retro_bench.md")
    log(f"\nwrote {out / 'retro_bench.md'} and retro_bench.csv")


def election(answers: Path, polls: Path) -> list[str]:
    if not answers.exists():
        raise ConfigError(f"{answers} not found (a survey's _answers.csv)")
    if not polls.exists():
        raise ConfigError(f"{polls} not found: list the poll average to compare with (see the example file)")
    P = yaml.safe_load(polls.read_text()) or {}
    A = pd.read_csv(answers)
    sim = A["answer"].value_counts(normalize=True) * 100
    L = []
    for name, spec in P.items():
        cand = list(spec["shares"])
        if not all(c in sim for c in cand):
            continue
        s2 = {c: sim[c] for c in cand}
        tot_s, tot_p = sum(s2.values()), sum(spec["shares"].values())
        m_s = 100 * (s2[cand[1]] - s2[cand[0]]) / tot_s
        m_p = 100 * (spec["shares"][cand[1]] - spec["shares"][cand[0]]) / tot_p
        L.append(f"| {name} | {spec.get('source', '')} ({spec.get('as_of', '')}) | "
                 + ", ".join(f"{c} {spec['shares'][c]:.1f}" for c in cand) + " | "
                 + ", ".join(f"{c} {s2[c]:.1f}" for c in cand)
                 + f" | {cand[1]} {m_p:+.1f} | {cand[1]} {m_s:+.1f} | {abs(m_s - m_p):.1f} |")
    return L


def report(R, PR, a, ai, memo, elec, path: Path):
    n = len(R)
    mean = {m: R[m].mean() for m in METHODS}
    best_real = "humansim_real"
    beat = lambda m, b: int((R[m] < R[b]).sum())
    L = []
    P = L.append
    model = "free stand-in AI (mock): AI rows are placeholders" if a.backend == "mock" else a.model
    P(f"# Retro benchmark: predicting GSS {a.test_year} from {', '.join(map(str, a.train_years))}\n")
    P(f"{n} General Social Survey questions. The {a.test_year} answers were hidden; each method predicted the "
      f"national answer mix and is scored by its **error in points**: how many people out of 100 would have to "
      f"change answer to match reality (0 = perfect). AI: {model}.\n")
    P("## Headline\n")
    P(f"- **humansim (real past answers, today's people): {mean['humansim_real']:.1f} points off on average** "
      f"across {n} questions; the last wave as-is: {mean['last_wave']:.1f}; AI alone: {mean['ai_only']:.1f}; "
      f"no information: {mean['no_info']:.1f}.")
    P(f"- humansim was closer than the last wave on **{beat(best_real, 'last_wave')} of {n}** questions and closer "
      f"than AI alone on **{beat(best_real, 'ai_only')} of {n}**.")
    if mean["humansim_real"] >= mean["last_wave"]:
        P(f"- Honest read: re-weighting past answers to today's people did **not** beat simply reusing the last "
          f"wave ({mean['humansim_real']:.1f} vs {mean['last_wave']:.1f}). Over {a.test_year - max(a.train_years)} "
          "years the population mix barely moved, so re-weighting added noise rather than signal. The real-data path "
          "is as good as the best simple baseline, not better.")
    P(f"- For a brand-new question (no real answers to use), **humansim with the AI per group: "
      f"{mean['humansim_ai']:.1f} points**, vs AI alone {mean['ai_only']:.1f}; closer than AI alone on "
      f"{beat('humansim_ai', 'ai_only')} of {n}.")
    if len(PR):
        pe = PR.groupby("method")["err"].mean()
        best = min(["humansim_ai", "ai_anchored", "ai_anchored_shrunk"], key=lambda m: pe.get(m, 99))
        P(f"- Within parties, the best group method is **{NAMES[best]}** ({pe.get(best, float('nan')):.1f} points), "
          f"vs {pe.get('ai_only_flat', float('nan')):.1f} for giving every party the AI's national answer and "
          f"{pe.get('last_wave', float('nan')):.1f} for last wave's real party splits.")
    P("")
    P("## Average error by method (points; lower is better)\n")
    P("| Method | Mean | Median | Worst question |")
    P("|---|---|---|---|")
    for m in METHODS:
        w = R.loc[R[m].idxmax()]
        P(f"| {NAMES[m]} | {R[m].mean():.1f} | {R[m].median():.1f} | {w[m]:.1f} ({w['question']}) |")
    if len(PR):
        P("\n## Party splits (error within Democrats, independents, Republicans)\n")
        P("| Method | Democrats | Independents | Republicans |")
        P("|---|---|---|---|")
        names = dict(NAMES, ai_only_flat="AI alone, same answer for every party")
        for m in ["last_wave", "humansim_real", "ai_only_flat", "humansim_ai", "ai_anchored", "ai_anchored_shrunk"]:
            s = PR[PR.method == m].groupby("party")["err"].mean()
            P(f"| {names[m]} | {s.get('Democrat', float('nan')):.1f} | {s.get('Independent', float('nan')):.1f} | "
              f"{s.get('Republican', float('nan')):.1f} |")
        P("\nThe two anchored rows have the same national answer as AI alone by design; they differ only in how "
          "they split it between groups. They help only if they beat 'AI alone, same answer for every party'.")
    if elec:
        P("\n## Election vs polls\n")
        P("| Race | Poll average | Polls | humansim | Poll margin | humansim margin | Margin miss (points) |")
        P("|---|---|---|---|---|---|---|")
        L.extend(elec)
        P("\nMargins are within the two named candidates. Polls are of registered or likely voters; humansim asks "
          "all adults and has no turnout model.")
    P("\n## Every question (error in points)\n")
    P("| Question | " + " | ".join(NAMES[m] for m in METHODS) + " |")
    P("|---|" + "---|" * len(METHODS))
    for _, r in R.iterrows():
        best = min(METHODS[:-1], key=lambda m: r[m])
        P(f"| {r['label'][:60]} | " + " | ".join((f"**{r[m]:.1f}**" if m == best else f"{r[m]:.1f}") for m in METHODS) + " |")
    P("\n## Caveats\n")
    P(f"- GSS {a.test_year} results were published before the AI's training cutoff, so the AI may remember some of "
      f"them; it said so for {memo} of {n} questions. The AI rows are therefore a best case.")
    P("- Opinions move slowly, so 'last wave as-is' is a strong baseline; beating it at all is meaningful, and "
      "the margin matters more than the win count.")
    P("- 'Today's people' uses the Census 2024 age x education mix and past party mix; the GSS's own sampling "
      "and wording changes between waves add error no method can remove.")
    if ai.backend != "mock":
        P(f"- AI calls: {ai.stats['calls']} (estimated ${ai.spent_est:.2f}); group answers reused from the tape: "
          f"{ai.stats['groups_from_tape']}.")
    path.write_text("\n".join(L) + "\n")
    print("\n".join(L[:12]))


if __name__ == "__main__":
    main()
