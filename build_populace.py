#!/usr/bin/env python3
"""Build POPULACE: synthetic people whose traits follow real public survey data.

    python fetch_data.py                       # once: download the free datasets (~900 MB)
    python build_populace.py                   # 50,000 people -> data/populace/
    python build_populace.py --n 200000 --seed 7

Writes:
  data/populace/persons.parquet   one row per synthetic person (backbone + every survey trait)
  data/populace/persons.csv.gz    the same, as CSV
  data/populace/codebook.yaml     every column: source, question, answer shares
  data/populace/report.md         checks: does the fused data keep the surveys' patterns?
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from humansim.catalog import ConfigError  # noqa: E402
from humansim.populace import ATUS_BANDS, build, weighted_shares  # noqa: E402


def tvd(a: dict, b: dict) -> float:
    return 0.5 * sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b))


def cramers_v(x: pd.Series, y: pd.Series, w=None) -> float:
    ok = x.notna() & y.notna()
    if ok.sum() < 30:
        return float("nan")
    t = pd.crosstab(x[ok], y[ok], values=None if w is None else w[ok.to_numpy()],
                    aggfunc=None if w is None else "sum").fillna(0).to_numpy(float)
    if t.shape[0] < 2 or t.shape[1] < 2:
        return float("nan")
    n = t.sum()
    e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / n
    chi2 = ((t - e) ** 2 / np.where(e > 0, e, 1)).sum()
    return float(np.sqrt(chi2 / n / (min(t.shape) - 1)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config/populace/sources.yaml"))
    ap.add_argument("--raw", default=str(ROOT / "data/raw"))
    ap.add_argument("--out", default=str(ROOT / "data/populace"))
    ap.add_argument("--n", type=int, default=50_000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--min-donors", type=int, default=5)
    a = ap.parse_args()
    t0 = time.time()
    try:
        P, code, donors, keysets, C = build(Path(a.config), Path(a.raw), a.n, a.seed, a.min_donors, out_dir=Path(a.out))
    except (ConfigError, FileNotFoundError) as e:
        raise SystemExit(f"ERROR: {e}\n(run `python fetch_data.py` first)")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    P.to_parquet(out / "persons.parquet", index=False)
    for stale in ("persons_unlinked.parquet", "link_report.md"):   # an old link run no longer matches
        (out / stale).unlink(missing_ok=True)
    P.to_csv(out / "persons.csv.gz", index=False)

    # ---------------- codebook
    srcname = {k: v["name"] for k, v in C["sources"].items()}
    book = {"_about": dict(rows=len(P), seed=a.seed, sources={k: dict(name=v["name"], license=v["license"],
                                                                       citation=v["citation"])
                                                                for k, v in C["sources"].items()})}
    book["_about"]["gss_anchors_per_item"] = code.get("_anchors", {})
    for c, info in code.items():
        if c not in P:
            continue
        entry = dict(info)
        entry["source_name"] = srcname.get(info["source"], info["source"])
        if P[c].dtype == object or str(P[c].dtype) == "category":
            entry["shares"] = weighted_shares(P[c])
        else:
            entry["mean"] = round(float(pd.to_numeric(P[c], errors="coerce").mean()), 2)
        entry["missing"] = round(float(P[c].isna().mean()), 4)
        book[c] = entry
    (out / "codebook.yaml").write_text(yaml.safe_dump(book, sort_keys=False, allow_unicode=True, width=120))

    # ---------------- report
    L = []
    p = L.append
    p("# POPULACE build report\n")
    p(f"{len(P):,} synthetic adults, seed {a.seed}, built in {time.time() - t0:.0f}s. "
      f"{len(P.columns)} columns: {sum(1 for c in P if c.startswith('gss_'))} from GSS, "
      f"{sum(1 for c in P if c.startswith('shed_'))} from SHED, {sum(1 for c in P if c.startswith('nhanes_'))} "
      f"from NHANES, {sum(1 for c in P if c.startswith('atus_'))} from ATUS, {sum(1 for c in P if c.startswith('ce_'))} "
      f"from CE, {sum(1 for c in P if c.startswith('twin_'))} from Twin-2K-500, {sum(1 for c in P if c.startswith('nfcs_'))} from FINRA NFCS, the rest from the Census backbone.\n")
    p("## 1. How closely donors matched\n")
    p("| Step | Keys tried | Median keys matched | Share matched on all keys |")
    p("|---|---|---|---|")
    for step, col in [("gss_core", "match_gss_core"), ("gss_items", "match_gss_items"), ("shed", "match_shed"),
                      ("nhanes", "match_nhanes"), ("atus", "match_atus"), ("ce", "match_ce"),
                      ("twin", "match_twin"), ("nfcs", "match_nfcs")]:
        if step not in keysets:
            continue
        k = keysets[step]
        if step == "gss_items":
            p(f"| {step} | {', '.join(k)} | {P[col].median():.0%} of keys (avg over items) | - |")
        else:
            p(f"| {step} | {', '.join(k)} | {P[col].median():.1f} of {len(k)} | {(P[col] >= len(k)).mean():.0%} |")
    p("\n## 2. Each trait: survey vs populace (overall answer mix)\n")
    p("Share of answers that differ (0% = identical). Small numbers mean the populace reproduces the survey; "
      "differences come from the populace having the Census mix of people rather than each survey's mix.\n")
    p("| Trait | Source | Survey vs populace |")
    p("|---|---|---|")
    pref = {"gss": "gss_", "shed": "shed_", "nhanes": "nhanes_", "ce": "ce_", "twin": "twin_", "nfcs": "nfcs_", "ce_diary": "ced_"}
    fit = []
    for src, D in donors.items():
        if src not in pref:
            continue
        D = D[[c for c in D.columns if not c.startswith("share_")]]   # numeric shares: not an answer mix
        for c in D.columns:
            col = pref[src] + c
            if col not in P or c.startswith("_"):
                continue
            d = tvd(weighted_shares(D[c], D["_w"].to_numpy()), weighted_shares(P[col]))
            fit.append((src, c, d))
    for src, c, d in sorted(fit, key=lambda x: -x[2])[:12]:
        p(f"| {c} | {src} | {d:.1%} |")
    p(f"\n(The 12 largest differences shown; median across all {len(fit)} traits: "
      f"{np.median([x[2] for x in fit]):.1%}.)\n")
    if "atus" in donors:
        A = donors["atus"]
        p("**Time use (ATUS).** Each person borrows a weekday diary and a weekend diary from look-alikes; their "
          "typical day is 5/7 weekday + 2/7 weekend. Average minutes per day:\n")
        p("| Activity | ATUS 2021-24 | Populace |")
        p("|---|---|---|")
        for g in ("sleep", "work", "screen", "socializing", "exercise", "chores", "childcare", "travel"):
            truth = sum(sh * np.average(A[A.weekend == wk][g], weights=A[A.weekend == wk]["_w"])
                        for wk, sh in ((False, 5 / 7), (True, 2 / 7)))
            p(f"| {g} | {truth:.0f} | {P[f'atus_{g}_min'].mean():.0f} |")
        p("\n(The populace has the Census mix of people, so small differences are expected.)\n")
    p("## 3. Do relationships survive?\n")
    p("Association strength (Cramer's V, 0 = none, 1 = perfect), measured in the survey and in the populace.\n")
    p("| Pair | Kind | In the survey | In the populace |")
    p("|---|---|---|---|")
    G, H, N = donors["gss"], donors["shed"], donors["nhanes"]
    checks = [
        ("education x gss_confsci", "trait vs demographic", G, "education", "consci", P, "education", "gss_consci"),
        ("age x gss_tvhours", "trait vs demographic", G, "age_band", "tvhours", P, "age_band", "gss_tvhours"),
        ("income x shed_EF1", "trait vs demographic", H, "income_band", "EF1", P, "income_band", "shed_EF1"),
        ("age x shed_S16_a (crypto)", "trait vs demographic", H, "age_band", "S16_a", P, "age_band", "shed_S16_a"),
        ("gss_polviews x gss_natenvir", "core x split-ballot GSS question", G, "polviews", "natenvir",
         P, "gss_polviews", "gss_natenvir"),
        ("gss_attend x gss_postlife", "core x split-ballot GSS question", G, "attend", "postlife",
         P, "gss_attend", "gss_postlife"),
        ("gss_happy x gss_satjob", "core x split-ballot GSS question", G, "happy", "satjob",
         P, "gss_happy", "gss_satjob"),
        ("gss_trust x gss_fair", "two split-ballot GSS questions", G, "trust", "fair", P, "gss_trust", "gss_fair"),
        ("gss_natenvir x gss_natsci", "two split-ballot GSS questions", G, "natenvir", "natsci", P, "gss_natenvir",
         "gss_natsci"),
        ("shed_B2 x shed_EF1", "two SHED questions (same donor)", H, "B2", "EF1", P, "shed_B2", "shed_EF1"),
        ("shed_FL0 x shed_S16_a", "two SHED questions (same donor)", H, "FL0", "S16_a", P, "shed_FL0", "shed_S16_a"),
    ]
    if "atus" in donors:
        A = donors["atus"]
        for g in ("work", "screen"):
            A[g + "_b"] = pd.cut(A[g], ATUS_BANDS[g][0], labels=ATUS_BANDS[g][1], right=False).astype(object)
        checks += [("employment x atus_work", "trait vs demographic (weekday diary)", A[~A.weekend], "employment",
                    "work_b", P, "employment", "atus_work"),
                   ("age x atus_screen", "trait vs demographic (weekday diary)", A[~A.weekend], "age_band",
                    "screen_b", P, "age_band", "atus_screen")]
    if "ce" in donors:
        E = donors["ce"]
        checks += [("income x ce_food_away", "trait vs demographic", E, "income_band", "food_away", P, "income_band",
                    "ce_food_away"),
                   ("ce_total_spend x ce_housing", "two CE answers (same donor)", E, "total_spend", "housing", P,
                    "ce_total_spend", "ce_housing")]
    if "twin" in donors:
        T = donors["twin"]
        PT = P.copy()
        pv = PT["gss_polviews"].astype(str)
        PT["ideo3"] = np.select([pv.str.contains("liberal"), pv.str.startswith("moderate"), pv.str.contains("conservative")],
                                ["Liberal", "Moderate", "Conservative"], None)
        PT["ideo3"] = PT["ideo3"].replace({None: np.nan})
        checks += [("ideology x twin_openness", "bridge + Twin answer (same Twin person)", T, "ideo3", "openness",
                    PT, "ideo3", "twin_openness"),
                   ("ideology x twin_value_tradition", "bridge + Twin answer (same Twin person)", T, "ideo3",
                    "value_tradition", PT, "ideo3", "twin_value_tradition"),
                   ("twin_spending_style x twin_overspend", "two Twin answers (same donor)", T, "spending_style",
                    "overspend", P, "twin_spending_style", "twin_overspend"),
                   ("twin_neuroticism x twin_risk_taking", "two Twin answers (same donor)", T, "neuroticism",
                    "risk_taking", P, "twin_neuroticism", "twin_risk_taking")]
    if "nfcs" in donors:
        N = donors["nfcs"]
        checks += [("savings (bridge) x nfcs_fraud", "bridge + NFCS answer (same NFCS person)", N, "ef", "fraud",
                    P, "shed_EF1", "nfcs_fraud"),
                   ("age x nfcs_p2p_phone", "matching key + NFCS answer", N, "age6", "p2p_phone",
                    P.assign(age6=P["age_band"].replace({"65-74": "65+", "75+": "65+"})), "age6", "nfcs_p2p_phone"),
                   ("nfcs_fraud x nfcs_fin_literacy", "two NFCS answers (same donor)", N, "fraud", "fin_literacy",
                    P, "nfcs_fraud", "nfcs_fin_literacy")]
    for name, kind, D, x, y, P2, px, py in checks:
        if x in D and y in D and px in P2 and py in P2:
            p(f"| {name} | {kind} | {cramers_v(D[x], D[y], D['_w'].to_numpy()):.2f} | {cramers_v(P2[px], P2[py]):.2f} |")
    p("\n**Across surveys** (no one answered both, so the only link is demographics plus the bridge questions):\n")
    p("| Pair | In the populace |")
    p("|---|---|")
    for x, y, note in [("gss_satfin", "shed_B2", "financial bridge"), ("gss_health", "nhanes_health_selfrated",
                       "health bridge"), ("gss_happy", "shed_B2", "no direct bridge"),
                       ("gss_polviews", "shed_S16_a", "no bridge"),
                       ("atus_exercise", "nhanes_active_level", "no bridge: two exercise measures"),
                       ("ce_food_away", "atus_socializing", "no bridge"),
                       ("gss_happy", "twin_neuroticism", "no direct bridge (Twin had no happiness question)"),
                       ("shed_B2", "twin_spending_style", "no bridge: money worries vs spending style"),
                       ("gss_trust", "nfcs_fraud", "no bridge: trust in people vs being scammed")]:
        if x not in P or y not in P:
            continue
        p(f"| {x} x {y} ({note}) | {cramers_v(P[x], P[y]):.2f} |")
    p("\n## 4. Limits\n")
    p("- **Time use (ATUS)** is a typical day built from one weekday and one weekend diary of two look-alikes, "
      "so one person's week is smoother than a real week. Phone use is not in ATUS screen time.")
    p("- **Spending (CE)** comes from a household with the same income, age, size and region. CE describes "
      "households and POPULACE describes people, so bigger households show up more often here (household "
      "spending bands differ by about 9%). Groceries stand in for food at home (the Interview survey's food-at-home "
      "total is empty).")
    p("- **Twin-2K-500** has only 2,058 people and no survey weights, so each Twin person is reused about "
      f"{len(P) // 2058 if 'twin' in donors else 0} times, and its raw answer mix (more college-educated and liberal than the US) is "
      "corrected only through matching on demographics, party, ideology and church attendance. Its differences in "
      "section 2 are mostly that correction, not errors.")
    p("- **FINRA NFCS** asks about scams in the *past year* only, so 'Not targeted' does not mean never "
      "targeted; and people under-report being fooled.")
    p("- **Conditional independence.** Traits from different surveys are linked only through demographics and the "
      "bridge questions. If two traits are related for reasons demographics don't capture (e.g. risk-taking and "
      "political views), the populace understates that link.")
    p("- **Split-ballot GSS questions** are each matched on the two core answers that predict them best (listed in "
      "the codebook), so links to those core answers hold. Links between two split-ballot questions are kept only "
      "as far as they run through the same core answers and demographics, so they come out weaker than in reality.")
    p("- **Bridges** link surveys by relative position (top, middle or bottom third) on similar questions: "
      "satisfaction with finances (GSS) and managing financially (SHED); self-rated health (GSS, SHED, NHANES). "
      "This assumes someone in the top third on one is in the top third on the other, which overstates how "
      "tightly the two are linked.")
    p("- **Different years:** GSS 2018-2024, SHED 2025, NHANES 2021-23, ATUS 2021-24, CE 2025, Twin-2K-500 2024-25, "
      "NFCS 2024, "
      "ACS 2024.")
    p("- **US adults only.**")
    p("\n## Sources\n")
    for k, v in C["sources"].items():
        p(f"- **{v['name']}** ({v['license']}). {v['citation']}")
    (out / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwrote {out}/persons.parquet, persons.csv.gz, codebook.yaml, report.md  ({time.time() - t0:.0f}s)")
    print("next (optional): python link_populace.py --backend anthropic   # link answers across surveys")


if __name__ == "__main__":
    main()
