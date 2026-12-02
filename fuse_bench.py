"""Benchmark: can an LLM supply the link between two surveys that different people answered?

The test uses GSS split-ballot questions. For a pair of questions answered by the same people
(e.g. trust x fairness), the true link is known. We pretend they came from two separate surveys:
  - half the respondents keep only question A (plus demographics) -> "survey A"
  - the other half keep only question B (plus demographics)       -> "survey B"
then rebuild the A x B table three ways and compare with the truth:
  unrelated  data only: A and B treated as unrelated once demographics are known
             (the conditional independence assumption, what POPULACE does today)
  llm        the LLM says how B answers differ across A answers; that shape is then adjusted
             (raking) so each demographic group's A and B answer mixes stay exactly as the
             surveys say. The LLM only decides the link, never the totals.
  blend      llm, but when the LLM predicts only a weak link (strength below --blend-below),
             its table is moved part of the way back toward "unrelated" (--blend, default halfway)
  oracle     same as llm, but the shape comes from the real data: the best any link can do
             with this method (an upper bound, not a real method)

    python fuse_bench.py                                   # mock LLM (no link: equals unrelated)
    python fuse_bench.py --backend anthropic --budget-usd 3
    python fuse_bench.py --backend anthropic --pairs 100 --model claude-haiku-5-5
    python fuse_bench.py --backend anthropic --blend 0.5 --blend-below 0.10   # reuses saved answers: free

Writes output/fusion/bench.md (report) and bench_pairs.csv (one row per pair).
LLM answers are cached in cache/fusion_llm.json, so reruns are free.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from humansim import populace as pp
from humansim.catalog import ConfigError
from humansim.survey import AI, json_from_text, qhash

HERE = Path(__file__).resolve().parent
MAX_OPTIONS = 7
NUMERIC_BINS = {"tvhours": [(0, 1, "0-1 hours"), (2, 3, "2-3 hours"), (4, 99, "4+ hours")],
                "wwwhr": [(0, 4, "0-4 hours/week"), (5, 14, "5-14 hours/week"), (15, 999, "15+ hours/week")]}

SYSTEM = """You are an expert on US public opinion and the General Social Survey (GSS).
You estimate how answers to one survey question differ depending on the answer to another,
among US adults in 2018-2024. Give realistic percentages, not stereotypes; many links are weak.
Reply with ONLY JSON."""


# ------------------------------------------------------------------ data
def bin_numeric(s: pd.Series, bins) -> pd.Series:
    num = pd.to_numeric(s.astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    out = pd.Series([None] * len(s), index=s.index, dtype=object)
    for lo, hi, lab in bins:
        out[(num >= lo) & (num <= hi)] = lab
    return out


def demo_key(G: pd.DataFrame) -> pd.Series:
    age = G.age_band.map({"18-24": "18-34", "25-34": "18-34", "35-44": "35-54", "45-54": "35-54",
                          "55-64": "55+", "65-74": "55+", "75+": "55+"})
    edu = G.education.map({"Less than high school": "HS or less", "High school": "HS or less",
                           "Some college/associate": "Some college", "Bachelor's": "BA+",
                           "Graduate degree": "BA+"})
    key = age.astype(object) + "|" + edu.astype(object) + "|" + G.sex.astype(object)
    return key.where(age.notna() & edu.notna() & G.sex.notna())


def load(raw: Path, cfg: dict, seed: int):
    G, labels, _ = pp.read_gss(raw, cfg, np.random.default_rng(seed), log=lambda *a: None)
    for c, bins in NUMERIC_BINS.items():
        if c in G:
            G[c] = bin_numeric(G[c], bins)
    G["_d"] = demo_key(G)
    items = [c for c in cfg["items"] if c in G and 2 <= G[c].nunique() <= MAX_OPTIONS]
    return G, labels, items


TWIN_BRIDGES = {"party3": ("politics", "In politics today, do you consider yourself a Republican, Democrat or Independent?"),
                "ideo3": ("politics", "In general, would you describe your political views as liberal, moderate or conservative?"),
                "attend3": ("religion", "Aside from weddings and funerals, how often do you attend religious services?")}
TWIN_DOMAIN = {"extraversion": "personality", "agreeableness": "personality", "conscientiousness": "personality",
               "neuroticism": "personality", "openness": "personality", "spending_style": "money",
               "overspend": "money", "underspend": "money", "dictator_give": "games", "trust_send": "games",
               "risk_taking": "games", "lose_weight": "health", "vaccine": "health", "value_wealth": "values",
               "value_tradition": "values", "value_excitement": "values"}


def load_twin(raw: Path, cfg: dict):
    """Twin-2K-500: the same people answered everything, so every cross-topic link is known."""
    T, q = pp.read_twin(raw, cfg)
    age = T.age4.map({"18-29": "18-34", "30-49": "35-54", "50-64": "55+", "65+": "55+"})
    edu = T.edu4.map({"HS or less": "HS or less", "Some college": "Some college", "Bachelor's": "BA+", "Graduate": "BA+"})
    T["_d"] = age + "|" + edu + "|" + T.sex
    labels = dict(q, **{k: v[1] for k, v in TWIN_BRIDGES.items()})
    domain = dict(TWIN_DOMAIN, **{k: v[0] for k, v in TWIN_BRIDGES.items()})
    items = [c for c in labels if c in T and 2 <= T[c].nunique() <= MAX_OPTIONS]
    return T, labels, items, domain


# ------------------------------------------------------------------ tables
def wtable(x, y, w, xo, yo) -> np.ndarray:
    t = np.zeros((len(xo), len(yo)))
    xi = pd.Categorical(x, xo).codes
    yi = pd.Categorical(y, yo).codes
    np.add.at(t, (xi, yi), w)
    return t


def cond(v, d, w, opts, cells, alpha=0.5) -> dict:
    """P(answer | demographic cell), smoothed."""
    out = {}
    df = pd.DataFrame(dict(v=v, d=d, w=w))
    overall = df.groupby("v")["w"].sum().reindex(opts, fill_value=0).to_numpy() + alpha
    overall /= overall.sum()
    for c in cells:
        s = df[df.d == c].groupby("v")["w"].sum().reindex(opts, fill_value=0).to_numpy()
        s = s + alpha * len(opts) * overall  # shrink small cells toward the overall mix
        out[c] = s / s.sum()
    return out


def rake(seed: np.ndarray, r: np.ndarray, c: np.ndarray, iters: int = 100) -> np.ndarray:
    m = np.maximum(seed, 1e-9).copy()
    for _ in range(iters):
        m *= (r / m.sum(1))[:, None]
        m *= (c / m.sum(0))[None, :]
    return m


def fuse(shape: np.ndarray | None, pa: dict, pb: dict, wd: dict) -> np.ndarray:
    """Combine per-cell A and B answer mixes. shape = None means unrelated."""
    out = 0
    for cell, wt in wd.items():
        a, b = pa[cell], pb[cell]
        out = out + wt * (np.outer(a, b) if shape is None else rake(shape, a, b))
    return out / out.sum()


def cramers_v(t: np.ndarray) -> float:
    t = t / t.sum()
    e = np.outer(t.sum(1), t.sum(0))
    chi = ((t - e) ** 2 / np.where(e > 0, e, 1)).sum()
    return float(np.sqrt(chi / (min(t.shape) - 1)))


def tvd(p: np.ndarray, q: np.ndarray) -> float:
    return float(0.5 * np.abs(p / p.sum() - q / q.sum()).sum())


# ------------------------------------------------------------------ LLM
TWIN_SYSTEM = """You are an expert on US adults' attitudes, personality and economic behavior.
You estimate how answers to one survey question differ depending on the answer to another,
among US adults in an online survey panel in 2024-2025. Give realistic percentages, not
stereotypes; many links are weak. Reply with ONLY JSON."""


def llm_shape(ai: AI, cache: dict, qa, oa, qb, ob, system: str = SYSTEM,
              who: str = "US adults (2018-2024)") -> np.ndarray:
    """Ask: among people who gave each answer to A, what % give each answer to B?"""
    key = qhash("fuse1", ai.backend, ai.model if ai.backend != "mock" else "-", qa, oa, qb, ob) if system == SYSTEM \
        else qhash("fuse1", ai.backend, ai.model if ai.backend != "mock" else "-", system, who, qa, oa, qb, ob)
    if key not in cache:
        if ai.backend == "mock":
            cache[key] = {x: {y: round(100 / len(ob), 2) for y in ob} for x in oa}   # knows nothing
        else:
            user = (f"Question A: {qa}\nAnswers to A: {json.dumps(oa)}\n\n"
                    f"Question B: {qb}\nAnswers to B: {json.dumps(ob)}\n\n"
                    f"For {who}, among people who gave each answer to Question A, "
                    "what percentage gave each answer to Question B? Each row sums to 100.\n"
                    'Reply as {"<answer to A>": {"<answer to B>": percent, ...}, ...}')
            ai._charge(ai.usd(1, (len(system) + len(user)) / 4, 400), "fusion benchmark")
            err = None
            for attempt in range(3):
                try:
                    msg = ai._client().messages.create(
                        model=ai.model, max_tokens=2000, system=system,
                        messages=[{"role": "user", "content": user}])
                    ai.stats["calls"] += 1
                    ai.stats["in_tok"] += msg.usage.input_tokens
                    ai.stats["out_tok"] += msg.usage.output_tokens
                    text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
                    cache[key] = json_from_text(text)
                    break
                except ConfigError:
                    raise
                except Exception as e:  # odd reply or network hiccup: try again
                    err = e
            else:
                raise RuntimeError(f"no usable answer after 3 tries: {err}")
    rows = cache[key]
    m = np.array([[float(rows.get(x, {}).get(y, 0) or 0) for y in ob] for x in oa])
    m = np.where(m.sum(1, keepdims=True) > 0, m, 1.0)
    return m / m.sum(1, keepdims=True)


# ------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="gss", choices=["gss", "twin"],
                    help="gss: split-ballot pairs; twin: Twin-2K-500 cross-topic pairs (same people answered both)")
    ap.add_argument("--config", default=HERE / "config/populace/sources.yaml")
    ap.add_argument("--raw", default=HERE / "data/raw")
    ap.add_argument("--out", default=HERE / "output/fusion")
    ap.add_argument("--backend", default="mock", choices=["mock", "anthropic"])
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--pairs", default="40", help="number of question pairs, or 'all'")
    ap.add_argument("--min-n", type=int, default=400, help="minimum people who answered both")
    ap.add_argument("--budget-usd", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--blend", type=float, default=0.5,
                    help="for weak predicted links, share of the way back toward 'unrelated' (0 = pure LLM)")
    ap.add_argument("--blend-below", type=float, default=0.10,
                    help="a link the LLM predicts weaker than this (Cramer's V) counts as weak")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config))["sources"][a.source]
    rng = np.random.default_rng(a.seed)
    if a.source == "twin":
        print("loading Twin-2K-500 ...")
        G, labels, items, domain = load_twin(Path(a.raw), cfg)
        G["_w"] = 1.0
        system, who, tag = TWIN_SYSTEM, "US adults in an online panel (2024-2025)", "twin_"
    else:
        print("loading GSS ...")
        G, labels, items = load(Path(a.raw), cfg, a.seed)
        domain = {}
        system, who, tag = SYSTEM, "US adults (2018-2024)", ""
    cand = []
    for x, y in itertools.combinations(items, 2):
        if domain and domain.get(x) == domain.get(y):
            continue                      # twin: only pairs from different topics, like two different surveys
        n = int((G[x].notna() & G[y].notna()).sum())
        if n >= a.min_n:
            cand.append((x, y, n))
    first = [p for p in cand if {p[0], p[1]} in ({"trust", "fair"}, {"ideo3", "openness"})]
    rest = [p for p in cand if p not in first]
    order = rng.permutation(len(rest))
    k = len(cand) if a.pairs == "all" else int(a.pairs)
    pairs = (first + [rest[i] for i in order])[:k]
    print(f"{len(cand)} pairs answered by >= {a.min_n} people; testing {len(pairs)}")

    ai = AI(a.backend, a.model, HERE / "cache")
    ai.budget = a.budget_usd
    cpath = HERE / "cache" / "fusion_llm.json"
    cache = json.loads(cpath.read_text()) if cpath.exists() else {}

    rows = []
    try:
        for i, (x, y, n) in enumerate(pairs, 1):
            D = G[G[x].notna() & G[y].notna() & G["_d"].notna()].reset_index(drop=True)
            ox = list(D[x].value_counts().index)
            oy = list(D[y].value_counts().index)
            w = D["_w"].to_numpy()
            truth = wtable(D[x], D[y], w, ox, oy)
            half = rng.random(len(D)) < 0.5                     # A keeps x, B keeps y
            cells = sorted(D["_d"].unique())
            pa = cond(D[x][half], D["_d"][half], w[half], ox, cells)
            pb = cond(D[y][~half], D["_d"][~half], w[~half], oy, cells)
            wd = D.groupby("_d")["_w"].sum().to_dict()           # demographic mix (Census in POPULACE)
            unrel = fuse(None, pa, pb, wd)
            try:
                shape_llm = llm_shape(ai, cache, labels.get(x, x), ox, labels.get(y, y), oy, system, who)
            except RuntimeError as e:
                print(f"  [{i}/{len(pairs)}] {x} x {y}: skipped ({e})")
                continue
            llm = fuse(shape_llm, pa, pb, wd)
            oracle = fuse(truth / truth.sum(1, keepdims=True), pa, pb, wd)
            weak = cramers_v(llm) < a.blend_below          # judged on the LLM's own prediction, not the truth
            blend = (1 - a.blend) * llm + a.blend * unrel if weak else llm
            r = dict(a=x, b=y, n=n, v_true=cramers_v(truth), v_unrelated=cramers_v(unrel),
                     v_llm=cramers_v(llm), v_blend=cramers_v(blend), v_oracle=cramers_v(oracle),
                     err_unrelated=tvd(unrel, truth), err_llm=tvd(llm, truth), err_blend=tvd(blend, truth),
                     err_oracle=tvd(oracle, truth), blended=bool(weak))
            for t in (0.05, 0.10, 0.15, 1.0):            # sensitivity: other thresholds, same blend share
                b2 = (1 - a.blend) * llm + a.blend * unrel if cramers_v(llm) < t else llm
                r[f"err_blend_{t:.2f}"] = tvd(b2, truth)
            rows.append(r)
            print(f"  [{i}/{len(pairs)}] {x} x {y}: true {r['v_true']:.2f}  unrelated {r['v_unrelated']:.2f}  "
                  f"llm {r['v_llm']:.2f}  blend {r['v_blend']:.2f}  oracle {r['v_oracle']:.2f}")
    except ConfigError as e:
        print(f"stopped early: {e}")
    finally:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        cpath.write_text(json.dumps(cache, indent=1))
    if not rows:
        return 1

    R = pd.DataFrame(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    R.round(4).to_csv(out / f"{tag}bench_pairs.csv", index=False)
    write_report(R, a, ai, out / f"{tag}bench.md")
    print(f"\nwrote {out / (tag + 'bench.md')} and {tag}bench_pairs.csv")
    return 0


def write_report(R: pd.DataFrame, a, ai: AI, path: Path):
    L = []
    p = L.append
    model = "mock (knows nothing, so it should equal 'unrelated')" if a.backend == "mock" else a.model
    src = "Twin-2K-500 cross-topic" if a.source == "twin" else "GSS"
    p(f"# Can an LLM link two surveys? {src} benchmark\n")
    p(f"LLM: {model}. Pairs: {len(R)} {src} questions answered by the same people (at least {a.min_n} each). "
      "Each pair is split in half to fake two separate surveys; the A x B table is rebuilt and compared "
      "with the truth.\n")
    p("- **unrelated**: data only; A and B unrelated once age, education and sex are known.")
    p("- **llm**: the LLM gives the link; raking keeps each demographic group's A and B mixes as the surveys say.")
    p(f"- **blend**: llm, but when the LLM itself predicts a weak link (strength below {a.blend_below:.2f}), "
      f"its table moves {a.blend:.0%} of the way back toward 'unrelated'. "
      f"{int(R.blended.sum())} of {len(R)} pairs were blended.")
    p("- **oracle**: the link from the real data (best case for this method, not usable in practice).\n")
    M = ["unrelated", "llm", "blend", "oracle"]
    p("## Summary\n")
    p("| | " + " | ".join(M) + " |")
    p("|---" * (len(M) + 1) + "|")
    rows_ = [("Median link strength (truth: %.2f)" % R.v_true.median(), lambda m: f"{R['v_' + m].median():.2f}"),
             ("Median error in link strength", lambda m: f"{(R['v_' + m] - R.v_true).abs().median():.3f}"),
             ("Median table error (share of people in the wrong cell)", lambda m: f"{R['err_' + m].median():.1%}"),
             ("Mean table error", lambda m: f"{R['err_' + m].mean():.1%}")]
    for lab, f in rows_:
        p(f"| {lab} | " + " | ".join(f(m) for m in M) + " |")
    tol = 0.002
    for m in ("llm", "blend"):
        dv = (R.v_unrelated - R.v_true).abs() - (R["v_" + m] - R.v_true).abs()
        de = R.err_unrelated - R["err_" + m]
        p(f"\n**{m}** vs unrelated. Link strength: closer in **{(dv > tol).mean():.0%}** of pairs, further in "
          f"{(dv < -tol).mean():.0%}. Whole table: closer in **{(de > tol).mean():.0%}**, further in "
          f"{(de < -tol).mean():.0%}, about the same in {(de.abs() <= tol).mean():.0%}.")
    gap = R.err_unrelated.median() - R.err_oracle.median()
    if gap > 0:
        p("\nOf the error a perfect link could remove (median-based): llm removes "
          f"**{(R.err_unrelated.median() - R.err_llm.median()) / gap:.0%}**, blend removes "
          f"**{(R.err_unrelated.median() - R.err_blend.median()) / gap:.0%}**.\n")
    if ai.stats["calls"]:
        p(f"LLM calls: {ai.stats['calls']}, about ${ai.usd(1, ai.stats['in_tok'], ai.stats['out_tok']):.2f}.\n")
    p(f"### Other thresholds (blend share {a.blend:.0%})\n")
    p("How the choice of 'weak' changes the result. Picking the best row here fits these pairs, so confirm "
      "it on new pairs before trusting it.\n")
    p("| blend links the LLM predicts below | pairs blended | median table error | mean table error | worse than unrelated |")
    p("|---|---|---|---|---|")
    p(f"| (never: pure llm) | 0 | {R.err_llm.median():.1%} | {R.err_llm.mean():.1%} | "
      f"{(R.err_llm - R.err_unrelated > tol).mean():.0%} |")
    for t in (0.05, 0.10, 0.15, 1.0):
        c = R[f"err_blend_{t:.2f}"]
        lab = "always" if t >= 1 else f"{t:.2f}"
        p(f"| {lab} | {int((R.v_llm < t).sum())} | {c.median():.1%} | {c.mean():.1%} | "
          f"{(c - R.err_unrelated > tol).mean():.0%} |")
    p("")
    p("## Every pair\n")
    p("Link strength is Cramer's V (0 = unrelated, 1 = perfectly linked).\n")
    p("| A | B | people | truth | unrelated | llm | blend | oracle | table error: unrelated / llm / blend |")
    p("|---|---|---|---|---|---|---|---|---|")
    for r in R.sort_values("v_true", ascending=False).itertuples():
        p(f"| {r.a} | {r.b} | {r.n} | {r.v_true:.2f} | {r.v_unrelated:.2f} | {r.v_llm:.2f} | {r.v_blend:.2f} "
          f"| {r.v_oracle:.2f} | {r.err_unrelated:.1%} / {r.err_llm:.1%} / {r.err_blend:.1%} |")
    p("\n## Caveats\n")
    if a.source == "twin":
        p("- Twin-2K-500 is an online panel (more educated and liberal than the US) with no weights; the links are "
          "real for these 2,058 people. Pairs are always from different topics (personality, money, games, values, "
          "health, politics, religion), the case POPULACE faces between surveys.")
        p("- Twin was published in 2025, so its exact cross-tabs are less likely to be in the LLM's training than GSS's.")
    else:
        p("- GSS is public and widely discussed, so the LLM may have seen these exact links during training. "
          "A pass here is an upper bound for brand-new survey pairs.")
    p("- Demographics are coarse (3 age bands x 3 education levels x sex) to keep groups large.")
    p("- Each half has only a few hundred to a few thousand people, so all three methods carry sampling noise.")
    path.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    sys.exit(main())
