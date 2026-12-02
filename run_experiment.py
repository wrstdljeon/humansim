#!/usr/bin/env python3
"""A/B (or A/B/C...) decision experiments inside humansim.

  python run_experiment.py                                            # config/experiments/book_price.yaml
  python run_experiment.py --experiment config/experiments/book_ab_population.yaml

Audience: one persona (repeated over many simulated "worlds") or a sampled population.
Every arm sees the SAME people living the SAME days with the SAME random draws; only the
item traits set by the arm differ, so differences between arms come from the item alone.
"""
from __future__ import annotations

import argparse
import copy
import csv
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

import numpy as np

from humansim.catalog import Catalog, ConfigError, load_yaml
from humansim.decisions import Decision, ItemType
from humansim.engine import DAY, Engine
from humansim.persona_compiler import Compiler
from humansim.persona_schema import PersonaSchema
from humansim.population import Population

ROOT = Path(__file__).resolve().parent


class OfferEngine(Engine):
    """Shows an offer at some activity starts; each person decides with the decision model."""

    def setup(self, offer, decision, item, dims, tastes, key):
        self.offer, self.decision, self.item = offer, decision, item
        self.dims, self.tastes, self.key = dims, tastes, key
        self.offer_cats = {self.cat.cat_idx[c] for c in offer["shown_during_categories"]}
        n = len(self.pop.users)
        self.exposures = [[] for _ in range(n)]
        self.bought_at = [None] * n
        self.shown_days = [defaultdict(int) for _ in range(n)]
        self.uidx = {id(u): k for k, u in enumerate(self.pop.users)}

    def start(self, u, i, t):
        super().start(u, i, t)
        if not hasattr(self, "offer") or self.cat.cat_of[i] not in self.offer_cats:
            return
        k = self.uidx[id(u)]
        if self.bought_at[k] is not None and self.offer.get("stop_after_purchase", True):
            return
        g = np.random.default_rng(self.key + (k, int(t * 10)))          # identical in every arm
        show_u, buy_u = g.random(2)
        day, hour = int(t // DAY), int((t / 60) % 24)
        if show_u >= self.offer["show_prob"] or self.shown_days[k][day] >= self.offer.get("max_per_day", 1):
            return
        self.shown_days[k][day] += 1
        p = self.decision.prob(self.dims[k], self.item, self.tastes[k], hour)
        bought = bool(buy_u < p)
        self.exposures[k].append(dict(day=day + 1, hour=hour, during=self.cat.ids[i], p_buy=round(p, 4), bought=bought))
        if bought:
            self.bought_at[k] = (day + 1, hour)


def sample_population(schema, spec, seed):
    rng = np.random.default_rng((seed, 31337))
    fixed, filt = spec.get("fixed") or {}, spec.get("filter") or {}
    out, tries = [], 0
    while len(out) < int(spec["n"]):
        tries += 1
        if tries > 200 * int(spec["n"]):
            raise ConfigError("population filter too strict: could not sample enough personas")
        r = schema.sample(rng, f"p{len(out):06d}", fixed)
        if all(r["dimensions"].get(a) in [str(x) for x in vals] for a, vals in filt.items()):
            out.append(r)
    return out


def ci95(diffs):
    if len(diffs) < 2:
        return float("nan"), float("nan")
    m, s = st.mean(diffs), st.stdev(diffs)
    h = 1.96 * s / math.sqrt(len(diffs))
    return m - h, m + h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", default=str(ROOT / "config/experiments/book_price.yaml"))
    ap.add_argument("--config", default=str(ROOT / "config"))
    ap.add_argument("--replicates", type=int)
    ap.add_argument("--out", default=str(ROOT / "output/experiments"))
    a = ap.parse_args()
    try:
        run(a)
    except ConfigError as e:
        raise SystemExit(f"CONFIG ERROR: {e}")


def run(a):
    cfg_dir, exp_path = Path(a.config), Path(a.experiment)
    exp = load_yaml(exp_path)
    seed = int(exp.get("seed", 42))
    sim = load_yaml(cfg_dir / "simulation.yaml")
    sim.update(days=int(exp["days"]))
    cat = Catalog(cfg_dir, sim)
    arch = load_yaml(cfg_dir / "archetypes.yaml")
    schema = PersonaSchema(cfg_dir / "persona_schema.yaml", cat)
    dspec = load_yaml(cfg_dir / "decisions.yaml")[exp["decision"]]
    itype = ItemType(cfg_dir / "items" / f"{dspec['item_type']}.yaml")
    dec = Decision(exp["decision"], dspec, schema, itype)

    # ---- audience
    aud = exp["audience"]
    single = "persona" in aud
    if single:
        pers = load_yaml(exp_path.parent / aud["persona"])
        seed = int(pers.get("seed", seed))
        recs = [schema.sample(np.random.default_rng(seed), pers["persona_id"], pers.get("fixed"))]
        label = pers["persona_id"]
    else:
        recs = sample_population(schema, aud["population"], seed)
        label = f"population of {len(recs):,}"
    R = a.replicates or int(exp.get("replicates", 200 if single else 1))
    comp = Compiler(dict(compiler="mock", cache="/tmp/exp_profiles.json"), cat, arch["archetypes"], ROOT)
    profs = comp.compile_all(recs)
    base = Population(cat, arch, np.random.default_rng(seed))
    base.generate_from_profiles(recs, [profs[comp.key(r)] for r in recs])
    dims = [r["dimensions"] for r in recs]
    sd = float(dspec.get("personal_taste_sd", 0.6))
    tastes = [float(np.random.default_rng((seed, 7777, k)).normal(0, sd)) for k in range(len(recs))]

    arms = exp["arms"]
    control = exp.get("control", next(iter(arms)))
    base_item = exp.get("item") or {}
    items = {k: itype.make(base_item, v) for k, v in arms.items()}

    def simulate(item, r, taste_list):
        pop = Population(cat, arch, np.random.default_rng((seed, r)))
        pop.users = copy.deepcopy(base.users)
        eng = OfferEngine(cat, pop, sim)
        eng.setup(exp["offer"], dec, item, dims, taste_list, key=(seed, r))
        eng.run()
        return eng

    res = {k: [] for k in arms}
    like = {k: [] for k in arms}
    rows = []
    for r in range(R):
        other = [float(np.random.default_rng((seed, 9999, r, k)).normal(0, sd)) for k in range(len(recs))] if single else None
        for k, item in items.items():
            e = simulate(item, r, tastes)
            for ui in range(len(recs)):
                ex = e.exposures[ui]
                res[k].append(dict(r=r, u=ui, seen=len(ex), first=ex[0]["bought"] if ex else None,
                                   bought=e.bought_at[ui] is not None, day=e.bought_at[ui][0] if e.bought_at[ui] else None,
                                   p_first=ex[0]["p_buy"] if ex else None))
                for x in ex:
                    rows.append(dict(replicate=r, arm=k, user=recs[ui]["persona_id"], **x))
            if single:
                like[k].append(simulate(item, r, other).bought_at[0] is not None)

    # ---- report
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = exp.get("name", exp_path.stem)
    ks = list(arms)
    L = [f"# Experiment: {name}\n",
         f"Audience: **{label}** · {exp['days']} simulated days · {R} replicate run(s) per arm · decision `{exp['decision']}`. "
         "Every arm sees the same people, days and random draws; only the item differs.\n"]
    L.append("## Arms\n")
    changed = sorted({t for k in ks for t in arms[k]})
    if changed:
        L.append("| arm | " + " | ".join(changed) + " |")
        L.append("|---|" + "---|" * len(changed))
        for k in ks:
            L.append(f"| {k}{' (control)' if k == control else ''} | " + " | ".join(str(items[k][t]) for t in changed) + " |")
    other_traits = {t: items[control][t] for t in itype.traits if t not in changed}
    L.append("\nAll other traits are the same in every arm: " +
             ", ".join(f"{t}={v}" for t, v in other_traits.items()) + ".\n")

    if single:
        d0 = dims[0]
        keys = ["age_bracket", "employment", "chronotype", "reading_habit", "price_sensitivity", "shopping_style",
                "frugality", "income_band", "online_shopping", "novelty_seeking", "interest_books_fiction"]
        L.append("## Who\n")
        L.append("- " + "; ".join(f"{k} = {d0.get(k)}" for k in keys))
        L.append(f"- personal taste: {tastes[0]:+.2f} (drawn once; spread among similar people sd {sd})\n")
        L.append("## Score at a typical evening moment (8 pm)\n")
        bd = {k: dec.utility(d0, items[k], tastes[0], 20) for k in ks}
        norm = lambda p: (p[0], p[1].split(" (")[0] if p[0] == "price" else p[1])
        labels = []
        for k in ks:
            for p in bd[k][1]:
                if norm(p) not in labels:
                    labels.append(norm(p))
        L.append("| part | " + " | ".join(f"arm {k}" for k in ks) + " |")
        L.append("|---|" + "---|" * len(ks))
        for lab in labels:
            vals = []
            for k in ks:
                v = sum(p[2] for p in bd[k][1] if norm(p) == lab)
                vals.append(f"{v:+.2f}" if v else "·")
            L.append(f"| {lab[0]}: {lab[1]} | " + " | ".join(vals) + " |")
        L.append("| **total score** | " + " | ".join(f"**{bd[k][0]:+.2f}**" for k in ks) + " |")
        L.append("| **chance she buys when shown** | " + " | ".join(
            f"**{100 * dec.prob(d0, items[k], tastes[0], 20):.1f}%**" for k in ks) + " |\n")

    L.append("## Results\n")
    L.append("| metric | " + " | ".join(f"arm {k}" for k in ks) + " |")
    L.append("|---|" + "---|" * len(ks))
    def pct(xs):
        xs = [x for x in xs if x is not None]
        return (100 * sum(xs) / len(xs)) if xs else float("nan")
    first = {k: [x["first"] for x in res[k]] for k in ks}
    within = {k: [x["bought"] for x in res[k] if x["seen"]] for k in ks}
    L.append("| **bought the first time shown** | " + " | ".join(f"**{pct(first[k]):.1f}%**" for k in ks) + " |")
    L.append(f"| bought within {exp['days']} days (of those shown it) | " + " | ".join(f"{pct(within[k]):.1f}%" for k in ks) + " |")
    L.append("| offers shown per person (avg) | " + " | ".join(f"{st.mean(x['seen'] for x in res[k]):.1f}" for k in ks) + " |")
    L.append("| revenue per 1,000 first showings | " + " | ".join(
        f"${10 * pct(first[k]) * float(items[k]['price']):,.0f}" for k in ks) + " |")
    if single:
        L.append("| people like her (taste redrawn) bought within the period | " +
                 " | ".join(f"{100 * sum(like[k]) / len(like[k]):.1f}%" for k in ks) + " |")
    L.append("")
    L.append(f"**Lift vs control ({control}), first showing** (paired: same person, same moment, same random draw):\n")
    for k in ks:
        if k == control:
            continue
        diffs = [(1.0 if y["first"] else 0.0) - (1.0 if x["first"] else 0.0)
                 for x, y in zip(res[control], res[k]) if x["first"] is not None and y["first"] is not None]
        pdiff = [y["p_first"] - x["p_first"] for x, y in zip(res[control], res[k])
                 if x["p_first"] is not None and y["p_first"] is not None]
        lo, hi = ci95(diffs)
        L.append(f"- arm {k}: {100 * st.mean(diffs):+.1f} points (95% CI {100 * lo:+.1f} to {100 * hi:+.1f}); "
                 f"average change in purchase probability {100 * st.mean(pdiff):+.1f} points")
    L.append("")

    if not single:
        segs = exp.get("segments") or ["price_sensitivity", "reading_habit", "age_bracket"]
        L.append("## By segment: bought the first time shown\n")
        for sgm in segs:
            L.append(f"**{sgm}**\n")
            L.append("| value | n | " + " | ".join(f"arm {k}" for k in ks) + " |")
            L.append("|---|---|" + "---|" * len(ks))
            order = list(schema.attrs[sgm]["values"])
            vals = sorted({d.get(sgm) for d in dims}, key=order.index)
            for v in vals:
                idx = {i for i, d in enumerate(dims) if d.get(sgm) == v}
                cells, n = [], 0
                for k in ks:
                    xs = [x["first"] for x in res[k] if x["u"] in idx and x["first"] is not None]
                    n = max(n, len(xs))
                    cells.append(f"{100 * sum(xs) / len(xs):.1f}%" if xs else "–")
                L.append(f"| {v} | {n} | " + " | ".join(cells) + " |")
            L.append("")

    L.append("## How to read this\n")
    L.append("- Chance per offer comes from the decision model in config/decisions.yaml (persona effects, item effects, "
             "persona x item interactions, price, time of day, personal taste, randomness).")
    L.append("- Period results also depend on how often the offer reaches each person, which follows their simulated routine.")
    L.append("- All effect sizes are illustrative defaults. The experiment shows how decisions respond to the item "
             "*under those assumptions*; calibrate with real sales or A/B data before treating results as forecasts.")
    text = "\n".join(L) + "\n"
    (out / f"{name}.md").write_text(text)
    with open(out / f"{name}_offers.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["replicate", "arm", "user", "day", "hour", "during", "p_buy", "bought"])
        w.writeheader(); w.writerows(rows)
    print(text)
    print(f"outputs in {out}/")


if __name__ == "__main__":
    main()
