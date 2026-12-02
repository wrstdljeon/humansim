"""humansim's own large persona schema: load, expand families, sample personas.

Sampling works like a small Bayesian network. Attributes are visited in
dependency order, and each one's base weights are multiplied by the
`depends` multipliers matching the values already drawn for its parents.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from .catalog import ConfigError, load_yaml


class PersonaSchema:
    def __init__(self, path: Path, cat):
        cfg = load_yaml(path)
        self.attrs: dict[str, dict] = {}
        for a in cfg.get("attributes", []):
            self._add(dict(a))
        for fam, spec in (cfg.get("families") or {}).items():
            src = spec.get("source")
            items = (list(cat.ids) if src == "catalog_actions"
                     else list(cat.categories) if src == "catalog_categories"
                     else list(spec.get("items", [])))
            if spec.get("source") == "catalog_actions":
                items = [i for i in items if i not in cat.trend_actions]
            items = [i for i in items if i not in set(spec.get("exclude_items", []))]
            ids_by_item = {}
            for it in items:
                aid = f"{fam}_{it}"
                ids_by_item[it] = aid
                self._add(dict(id=aid, group=spec.get("group", fam), values=dict(spec["values"]),
                               description=spec.get("description", "{item}").format(item=it.replace("_", " ")),
                               family=fam, item=it))
            for drv in spec.get("drivers", []) or []:
                if drv.get("items") == "*":
                    targets = list(ids_by_item.values())
                elif "items_in_category" in drv:
                    c = drv["items_in_category"]
                    targets = [ids_by_item[i] for i in items
                               if i in cat.idx and cat.actions[cat.idx[i]]["cat"] == c]
                else:
                    targets = [ids_by_item[i] for i in drv["items"] if i in ids_by_item]
                for t in targets:
                    self._merge_depends(t, drv["depends"])
        # attributes the survey planner (LLM) added as generic: always part of the main schema
        gen = Path(path).with_name("persona_schema.generated.yaml")
        self.generated_ids = []
        if gen.exists():
            for a in (load_yaml(gen) or {}).get("attributes", []) or []:
                self._add(dict(a))
                self.generated_ids.append(a["id"])
        self.subdomains_loaded = []
        self._check_and_order()

    def extend(self, path: Path, name: str | None = None):
        """Load extra attributes (a persona subdomain file) on top of the main schema."""
        cfg = load_yaml(path) or {}
        for a in cfg.get("attributes", []) or []:
            if a["id"] not in self.attrs:
                self._add(dict(a))
        self.subdomains_loaded.append(name or Path(path).stem)
        self._check_and_order()

    # ------------------------------------------------------------------
    def _add(self, a: dict):
        if a["id"] in self.attrs:
            raise ConfigError(f"persona schema: duplicate attribute {a['id']}")
        a["values"] = {str(k): float(v) for k, v in a["values"].items()}
        a.setdefault("depends", {})
        a["depends"] = {p: {str(pv): {str(cv): float(m) for cv, m in mm.items()} for pv, mm in d.items()}
                        for p, d in a["depends"].items()}
        self.attrs[a["id"]] = a

    def _merge_depends(self, target: str, dep: dict):
        cur = self.attrs[target]["depends"]
        for p, d in dep.items():
            for pv, mm in d.items():
                slot = cur.setdefault(p, {}).setdefault(str(pv), {})
                for cv, m in mm.items():
                    slot[str(cv)] = slot.get(str(cv), 1.0) * float(m)

    def _check_and_order(self):
        for a in self.attrs.values():
            for p, d in a["depends"].items():
                if p not in self.attrs:
                    raise ConfigError(f"persona schema: {a['id']} depends on unknown '{p}'")
                for pv, mm in d.items():
                    if pv not in self.attrs[p]["values"]:
                        raise ConfigError(f"persona schema: {a['id']} depends on {p}={pv!r}, not a value of {p}")
                    for cv in mm:
                        if cv not in a["values"]:
                            raise ConfigError(f"persona schema: {a['id']}: {cv!r} not one of its values")
        # topological order
        order, state = [], {}

        def visit(k, stack=()):
            if state.get(k) == 2:
                return
            if state.get(k) == 1:
                raise ConfigError(f"persona schema: dependency cycle {' -> '.join(stack + (k,))}")
            state[k] = 1
            for p in self.attrs[k]["depends"]:
                visit(p, stack + (k,))
            state[k] = 2
            order.append(k)

        for k in self.attrs:
            visit(k)
        self.order = order
        self.groups = defaultdict(list)
        for k, a in self.attrs.items():
            self.groups[a["group"]].append(k)

    # ------------------------------------------------------------------
    def sample(self, rng: np.random.Generator, pid: str, fixed: dict | None = None,
               allowed: dict | None = None) -> dict:
        """Sample a persona. `fixed` pins chosen attributes; `allowed` limits an attribute to some
        of its values (e.g. 'Not working' -> Unemployed, Homemaker, Retired or Student). The rest
        are sampled conditionally on them, so the persona stays coherent."""
        fixed = {k: str(v) for k, v in (fixed or {}).items()}
        allowed = {k: {str(x) for x in v} for k, v in (allowed or {}).items() if k in self.attrs}
        for k, v in fixed.items():
            if k not in self.attrs:
                raise ConfigError(f"persona: unknown attribute '{k}'")
            if v not in self.attrs[k]["values"]:
                raise ConfigError(f"persona: {k}={v!r} not one of {list(self.attrs[k]['values'])}")
        vals: dict[str, str] = {}
        for k in self.order:
            if k in fixed:
                vals[k] = fixed[k]
                continue
            a = self.attrs[k]
            names = list(a["values"])
            w = np.array([a["values"][n] for n in names])
            for p, d in a["depends"].items():
                mm = d.get(vals[p])
                if mm:
                    w = w * np.array([mm.get(n, 1.0) for n in names])
            if k in allowed:
                ok = np.array([n in allowed[k] for n in names])
                if ok.any():
                    w = np.where(ok, np.where(w > 0, w, np.array([a["values"][n] for n in names])), 0.0)
            s = w.sum()
            if s <= 0:                       # all combinations ruled out: fall back to base
                w = np.array([a["values"][n] for n in names]); s = w.sum()
            vals[k] = names[int(np.searchsorted(np.cumsum(w), rng.random() * s, side="right"))]
        return dict(persona_id=pid, source="humansim_schema", dimensions=vals)

    def summary(self) -> str:
        g = {k: len(v) for k, v in sorted(self.groups.items(), key=lambda x: -len(x[1]))}
        return f"persona schema: {len(self.attrs)} attributes in {len(g)} groups {g}"
