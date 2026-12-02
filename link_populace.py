"""Link answers across surveys inside POPULACE, using Claude plus the blend rule.

Inside POPULACE, each person's GSS answers, SHED answers, NHANES answers, ATUS day and CE household
come from different look-alike donors, so across surveys they are unrelated once demographics are
known (politics x crypto comes out about 0). This step:

  1. asks Claude, once per pair in config/populace/links.yaml, how the answers go together
     ("among people who answered A this way, what % answer B each way?"); cached, so reruns are free;
  2. blends weak links halfway back toward "unrelated" (the rule measured by fuse_bench.py);
  3. re-deals whole donor answer sets (all SHED answers of one donor travel together, etc.) among
     people with the same age, education, sex and income, so each survey's own patterns and every
     demographic link stay exactly as they were; only the cross-survey links change. The re-deal
     swaps answer sets between pairs of people and keeps a swap with probability set by the target
     links (Metropolis), so the links land near Claude's numbers instead of being pushed to extremes.

    python link_populace.py                                   # mock: no links, checks the pipeline
    python link_populace.py --backend anthropic --budget-usd 2

Writes data/populace/persons.parquet (linked; the unlinked original is kept as
persons_unlinked.parquet) and data/populace/link_report.md.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from fuse_bench import cramers_v, llm_shape, rake
from humansim.catalog import ConfigError
from humansim.survey import AI

HERE = Path(__file__).resolve().parent
PREFIX = {"shed": "shed_", "nhanes": "nhanes_", "atus": "atus_", "ce": "ce_", "twin": "twin_", "nfcs": "nfcs_"}


def table(x: pd.Series, y: pd.Series, xo, yo) -> np.ndarray:
    xi, yi = pd.Categorical(x, xo).codes, pd.Categorical(y, yo).codes
    ok = (xi >= 0) & (yi >= 0)
    t = np.zeros((len(xo), len(yo)))
    np.add.at(t, (xi[ok], yi[ok]), 1)
    return t


def v_of(x: pd.Series, y: pd.Series) -> float:
    ok = x.notna() & y.notna()
    xo, yo = sorted(x[ok].unique()), sorted(y[ok].unique())
    return cramers_v(table(x[ok], y[ok], xo, yo) + 1e-9)


def cell_independent(P, a, b, xo, yo, cells) -> np.ndarray:
    """The a x b table if a and b were unrelated inside every cell (what random re-dealing gives)."""
    out = np.zeros((len(xo), len(yo)))
    df = pd.DataFrame({"a": pd.Categorical(P[a], xo), "b": pd.Categorical(P[b], yo), "c": cells})
    for _, g in df.groupby("c", sort=False):
        ca = g["a"].value_counts().reindex(xo, fill_value=0).to_numpy(float)
        cb = g["b"].value_counts().reindex(yo, fill_value=0).to_numpy(float)
        if ca.sum() and cb.sum():
            out += np.outer(ca, cb) / len(g)
    return out + 0.5


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=HERE / "config/populace/links.yaml")
    ap.add_argument("--dir", default=HERE / "data/populace")
    ap.add_argument("--backend", default="mock", choices=["mock", "anthropic"])
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--budget-usd", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=400, help="swap rounds (each tries one swap per person pair)")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config))
    d = Path(a.dir)
    src = d / "persons_unlinked.parquet"
    if not src.exists():                      # first run: keep the unlinked original
        if not (d / "persons.parquet").exists():
            raise SystemExit("data/populace/persons.parquet not found: run `python build_populace.py` first")
        shutil.copy(d / "persons.parquet", src)
    P = pd.read_parquet(src)
    book = yaml.safe_load(open(d / "codebook.yaml")) or {}
    q = lambda c: (book.get(c) or {}).get("question", c)
    rng = np.random.default_rng(a.seed)
    ai = AI(a.backend, a.model, HERE / "cache")
    ai.budget = a.budget_usd
    cpath = HERE / "cache" / "fusion_llm.json"
    cache = json.loads(cpath.read_text()) if cpath.exists() else {}
    blend, below = float(cfg.get("blend", 0.5)), float(cfg.get("blend_below", 0.10))
    cells = P[cfg["cells"]].astype(object).fillna("?").astype(str).agg("|".join, axis=1).to_numpy()
    before = P.copy()
    rows = []

    try:
        for survey, cols in cfg["link"].items():
            bundle = [c for c in P.columns if c.startswith(PREFIX[survey])] + [f"match_{survey}"]
            bundle = [c for c in bundle if c in P]
            if not bundle:
                print(f"{survey}: not in POPULACE, skipped")
                continue
            # each term: a weight table w[x, y] = target joint / what random re-dealing inside cells gives
            terms = []
            anchors = (cfg.get("anchors_for") or {}).get(survey, cfg["anchors"])
            pairs = [(an, b, "link") for an in anchors for b in cols] + \
                    [(an, b, "keep") for an, b in (cfg.get("keep") or {}).get(survey, [])]
            for an, b, kind in pairs:
                if an not in P or b not in P:
                    continue
                xo = list(P[an].dropna().value_counts().index)
                yo = list(P[b].dropna().value_counts().index)
                base = cell_independent(P, an, b, xo, yo, cells)          # unrelated within each cell
                now = table(P[an], P[b], xo, yo) + 0.5
                if kind == "keep":
                    T, v_ai, weak = now, None, False                      # bridges: keep what matching built
                else:
                    S = llm_shape(ai, cache, q(an), xo, q(b), yo)        # P(b | an) from the AI
                    px = now.sum(1) / now.sum()
                    py = now.sum(0) / now.sum()
                    T = rake(S * px[:, None], px, py)
                    v_ai, v_base = cramers_v(T), cramers_v(base)
                    weak = v_ai < below
                    if v_ai <= v_base:          # AI expects no more link than demographics already give
                        T = base
                    elif weak:                  # weak: halfway back to "unrelated once demographics known"
                        T = (1 - blend) * T / T.sum() + blend * base / base.sum()
                M = np.log(np.maximum(T / T.sum(), 1e-9)) - np.log(np.maximum(base / base.sum(), 1e-9))
                terms.append((an, b, xo, yo, np.clip(M, -4, 4), v_ai, weak, kind))
            # re-deal this survey's answer sets: swap between people in the same cell, keeping a swap with
            # probability min(1, weight ratio) (Metropolis). This samples deals in proportion to the targets.
            xs = [pd.Categorical(P[t[0]], t[2]).codes for t in terms]
            ys = [pd.Categorical(P[t[1]], t[3]).codes for t in terms]
            Ms = [t[4] for t in terms]
            assign = np.arange(len(P))
            cell_id = pd.factorize(cells)[0]

            def w(i, j):                       # log weight of person i holding answer set j
                out = np.zeros(len(i))
                for x, y, M in zip(xs, ys, Ms):
                    xi, yj = x[i], y[j]
                    ok = (xi >= 0) & (yj >= 0)
                    out[ok] += M[xi[ok], yj[ok]]
                return out
            acc = 0
            for _ in range(a.rounds):
                order = np.lexsort((rng.random(len(P)), cell_id))
                cid = cell_id[order]
                same = cid[0::2][: len(order) // 2] == cid[1::2][: len(order) // 2]
                i, j = order[0::2][: len(order) // 2][same], order[1::2][: len(order) // 2][same]
                ai_, aj = assign[i], assign[j]
                delta = w(i, aj) + w(j, ai_) - w(i, ai_) - w(j, aj)
                ok = np.log(rng.random(len(i))) < delta
                assign[i[ok]], assign[j[ok]] = aj[ok], ai_[ok]
                acc += ok.sum()
            for c in bundle:
                P[c] = before[c].to_numpy()[assign]
            for an, b, xo, yo, M, v_ai, weak, kind in terms:
                rows.append(dict(survey=survey, a=an, b=b, before=v_of(before[an], before[b]), ai=v_ai,
                                 blended=weak, after=v_of(P[an], P[b]), kind=kind))
            print(f"{survey}: {len(bundle)} answers move together; {len(terms)} links; "
                  f"{(assign != np.arange(len(P))).mean():.0%} of people got another donor's set")
    except ConfigError as e:
        raise SystemExit(f"CONFIG ERROR: {e}")
    finally:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        cpath.write_text(json.dumps(cache, indent=1))

    P.to_parquet(d / "persons.parquet", index=False)
    P.to_csv(d / "persons.csv.gz", index=False)
    write_report(P, before, pd.DataFrame(rows), a, ai, d / "link_report.md")
    print(f"wrote {d / 'persons.parquet'} (linked) and link_report.md; unlinked original: persons_unlinked.parquet")
    return 0


def write_report(P, before, R, a, ai, path):
    L = []
    p = L.append
    model = "mock (knows nothing: links stay about 0)" if a.backend == "mock" else a.model
    p("# POPULACE cross-survey links\n")
    p(f"AI: {model}. Link strength is Cramer's V (0 = unrelated, 1 = perfectly linked). 'Before' is POPULACE "
      "without links (only demographics connect surveys); 'Claude' is the AI's predicted link (blended toward "
      "unrelated when weak); 'After' is what POPULACE now has.\n")
    p("| Survey | GSS answer | Other answer | Before | Claude | After |")
    p("|---|---|---|---|---|---|")
    for r in R[R.kind == "link"].itertuples():
        p(f"| {r.survey} | {r.a} | {r.b} | {r.before:.2f} | {r.ai:.2f}{' (weak, blended)' if r.blended else ''} | {r.after:.2f} |")
    if (R.kind == "keep").any():
        p("\n**Bridges kept** (links POPULACE already had from matching):\n")
        p("| Pair | Before | After |")
        p("|---|---|---|")
        for r in R[R.kind == "keep"].itertuples():
            p(f"| {r.a} x {r.b} | {r.before:.2f} | {r.after:.2f} |")
    p("\n**Unchanged by design** (answers from the same survey travel together, and people only swap within "
      "the same age, education, sex and income):\n")
    p("| Pair | Before | After |")
    p("|---|---|---|")
    for x, y in [("shed_B2", "shed_EF1"), ("income_band", "shed_EF1"), ("age_band", "atus_screen"),
                 ("income_band", "ce_food_away"), ("gss_polviews", "gss_partyid")]:
        if x in P and y in P:
            p(f"| {x} x {y} | {v_of(before[x], before[y]):.2f} | {v_of(P[x], P[y]):.2f} |")
    p("\n## Caveats\n")
    p("- The links are Claude's estimates, not measured: no one answered both surveys. The GSS benchmark "
      "(fuse_bench.py) shows Claude gets strong links right and is weaker on weak ones, so weak links are blended.")
    p("- Answers linked to several GSS answers at once are a compromise between them; check the 'After' column.")
    if ai.stats["calls"]:
        p(f"- AI calls this run: {ai.stats['calls']} (others came from the cache).")
    path.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    sys.exit(main())
