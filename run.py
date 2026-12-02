#!/usr/bin/env python3
"""Run the human-behavior simulation.

  python run.py                         # new population from config/simulation.yaml
  python run.py --users 1000 --days 14
  python run.py --population output/population.json --days 7   # continue evolving
  python run.py --validate              # check config only
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from humansim.catalog import Catalog, ConfigError, load_yaml
import json

from humansim.agent_bridge import AgentBridge
from humansim.engine import Engine
from humansim.persona_compiler import Compiler, load_personas
from humansim.persona_schema import PersonaSchema
from humansim.populace_people import load_populace_personas
from humansim.population import Population
from humansim.report import build_report, write_events_csv

ROOT = Path(__file__).resolve().parent


def build_personas(sim_cfg, cat, arch_cfg, rng, cfg_dir, out, args):
    """Sample personas from the schema, compile each into a behavior profile (cached)."""
    pc = dict(sim_cfg.get("personas") or {})
    src = sim_cfg.get("persona_source")
    pc["source"] = {"schema": "schema", "folder": "folder", "populace": "populace"}.get(src, "schema")
    schema = PersonaSchema(cfg_dir / "persona_schema.yaml", cat) if pc["source"] in ("schema", "populace") else None
    if schema:
        print(schema.summary())
    n = int(sim_cfg["n_users"])
    pp = sim_cfg.get("populace") or {}
    persons = ROOT / pp.get("persons", "data/populace/persons.parquet")
    if pc["source"] == "populace" and not persons.exists():
        print(f"  note: {persons} not found (run `python build_populace.py`); using persona_source: schema instead")
        pc["source"] = "schema"
    if pc["source"] == "populace":
        recs = load_populace_personas(persons,
                                      cfg_dir / "populace" / "persona_map.yaml", schema, rng, n)
        print(f"  {n} people drawn from POPULACE; their real survey answers kept for survey mode")
    else:
        recs = load_personas(pc, rng, n, ROOT, schema)
    comp = Compiler(pc, cat, arch_cfg["archetypes"], ROOT)
    todo, usd = comp.estimate(recs)
    budget = float(pc.get("budget_usd", 5))
    print(f"persona compiler: {comp.backend} ({comp.model if comp.backend != 'mock' else 'rules'}); "
          f"{todo} to compile, est. ${usd:.2f} (budget ${budget:.2f})")
    if usd > budget:
        raise SystemExit(f"estimated persona-compile cost ${usd:.2f} exceeds personas.budget_usd "
                         f"${budget:.2f}; raise it or lower n_users")
    profs = comp.compile_all(recs)
    print(f"  compile stats: {comp.stats}")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "personas.jsonl", "w") as f:
        for r in recs:
            p = profs[comp.key(r)]
            rec = dict(persona_id=r["persona_id"], dimensions=r["dimensions"], profile=p)
            if r.get("populace"):
                rec.update(source="populace", populace_id=r["populace_id"], populace=r["populace"])
            f.write(json.dumps(rec) + "\n")
    AgentBridge.personas = {r["persona_id"]: r for r in recs}
    return recs, [profs[comp.key(r)] for r in recs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config"))
    ap.add_argument("--out", default=str(ROOT / "output"))
    ap.add_argument("--users", type=int)
    ap.add_argument("--days", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--population", help="continue from a saved population.json")
    ap.add_argument("--no-events", action="store_true", help="skip the big events.csv")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--allow-agent", action="store_true",
                    help="override is_allow_agent_to_access_web_app=true for this run")
    args = ap.parse_args()

    cfg_dir, out = Path(args.config), Path(args.out)
    sim_cfg = load_yaml(cfg_dir / "simulation.yaml")
    for k in ("users", "days", "seed"):
        v = getattr(args, k)
        if v is not None:
            sim_cfg["n_users" if k == "users" else k] = v

    try:
        cat = Catalog(cfg_dir, sim_cfg)
        arch_cfg = load_yaml(cfg_dir / "archetypes.yaml")
        rng = np.random.default_rng(sim_cfg.get("seed", 0))
        pop = Population(cat, arch_cfg, rng)
        rc = (sim_cfg.get("populace") or {}).get("rhythm") or {}
        rpath = ROOT / rc.get("file", "data/populace/atus_rhythms.npz")
        if rc.get("enabled", True) and rpath.exists():
            from humansim.rhythm import Rhythms
            pop.rhythms = Rhythms(rpath, cat, rc)
        print(cat.summary())
        if args.validate:
            pop.generate(50)
            print("config OK")
            return
        if args.population:
            notes = pop.load(Path(args.population))
            print(f"loaded {len(pop.users)} users at day {pop.day}; "
                  f"{len(notes)} new-action inheritances")
        elif sim_cfg.get("persona_source", "archetype") == "archetype":
            pop.generate(int(sim_cfg["n_users"]))
        else:
            personas = build_personas(sim_cfg, cat, arch_cfg, rng, cfg_dir, out, args)
            pop.generate_from_profiles(*personas)
            nr = sum(u.rhythm is not None for u in pop.users)
            if nr:
                print(f"  real daily rhythm (ATUS diaries) for {nr:,} of {len(pop.users):,} people")
        ov = cfg_dir / "user_overrides.yaml"
        if ov.exists():
            pop.apply_overrides(load_yaml(ov))
    except ConfigError as e:
        raise SystemExit(f"CONFIG ERROR: {e}")

    out.mkdir(parents=True, exist_ok=True)
    (out / "agent_sessions.jsonl").unlink(missing_ok=True)
    if args.allow_agent:
        sim_cfg["is_allow_agent_to_access_web_app"] = True
    try:
        bridge = AgentBridge(sim_cfg, cat, rng, out)
    except ConfigError as e:
        raise SystemExit(f"CONFIG ERROR: {e}")
    print("agent web/app access:", "ON" + (" (dry run)" if bridge.enabled and bridge.dry_run else "")
          if bridge.enabled else "OFF")
    t = time.time()
    eng = Engine(cat, pop, sim_cfg, bridge if bridge.enabled else None)
    ev = eng.run()
    print(f"simulated days {eng.start_day + 1}-{eng.start_day + eng.days} "
          f"({sim_cfg['start_date']} + {eng.start_day} days onward)")
    print(f"simulated {len(pop.users)} users x {eng.days} days -> "
          f"{len(ev['act']):,} events in {time.time() - t:.1f}s")

    pop.save(out / "population.json")
    if sim_cfg.get("write_events_csv", True) and not args.no_events:
        write_events_csv(out / "events.csv", ev, cat, pop, sim_cfg["start_date"], eng.start_day)
    text = build_report(out, ev, cat, pop, eng, eng.days, eng.weekday0)
    print("\n" + text)
    if bridge.enabled:
        st = {}
        for r in bridge.sessions:
            st[r["status"]] = st.get(r["status"], 0) + 1
        print(f"agent sessions: {len(bridge.sessions)} {st} -> {out}/agent_sessions.jsonl")
    print(f"outputs in {out}/")


if __name__ == "__main__":
    main()
