"""Load the YAML config into dense numpy arrays the engine can use fast."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

ACTION_DEFAULTS = dict(w=1.0, weekend=1.0, cooldown=0.0, min=1.0, max=None,
                       optional=False, group=None, tags=(), next=None,
                       enter=None, exit=False, circadian=True, repeatable=False)


class ConfigError(ValueError):
    pass


def load_yaml(path: Path):
    with open(path) as f:
        return yaml.safe_load(f) or {}


def hour_profile(spec: dict, name: str = "?") -> np.ndarray:
    arr = np.full(24, float(spec.get("default", 0.0)))
    for r in spec.get("ranges", []):
        s, e, w = r
        if not (0 <= s < e <= 24):
            raise ConfigError(f"profile {name}: bad range {r} (use 0<=start<end<=24, split wraps)")
        arr[int(s):int(e)] = float(w)
    return arr


class Catalog:
    """All actions, categories, profiles and the transition matrix."""

    def __init__(self, cfg_dir: Path, sim_cfg: dict):
        acfg = load_yaml(cfg_dir / "actions.yaml")
        tcfg = load_yaml(cfg_dir / "transitions.yaml")

        self.profiles = {k: hour_profile(v, k) for k, v in acfg["profiles"].items()}
        self.trend_actions: set[str] = set()
        actions = [dict(a) for a in acfg["actions"]]
        for tr in sim_cfg.get("trends", []) or []:
            if "action" in tr:
                actions.append(dict(tr["action"]))
                self.trend_actions.add(tr["action"]["id"])

        for a in actions:
            for k, v in ACTION_DEFAULTS.items():
                a.setdefault(k, v)
            for req in ("id", "cat", "mean", "sd", "profile"):
                if req not in a:
                    raise ConfigError(f"action {a.get('id', a)} missing '{req}'")
            if a["max"] is None:
                a["max"] = a["mean"] + 6 * a["sd"]
            if a["group"] is None:
                a["group"] = a["id"]
            a["tags"] = list(a["tags"] or [])

        self.actions = actions
        self.ids = [a["id"] for a in actions]
        if len(set(self.ids)) != len(self.ids):
            dup = sorted({i for i in self.ids if self.ids.count(i) > 1})
            raise ConfigError(f"duplicate action ids: {dup}")
        self.idx = {a: i for i, a in enumerate(self.ids)}
        self.n = len(actions)

        self.categories = list(tcfg["categories"])
        self.cat_idx = {c: i for i, c in enumerate(self.categories)}
        for a in actions:
            if a["cat"] not in self.cat_idx:
                raise ConfigError(f"action {a['id']}: unknown category '{a['cat']}'")
            if a["profile"] not in self.profiles:
                raise ConfigError(f"action {a['id']}: unknown profile '{a['profile']}'")

        f = lambda k: np.array([float(a[k]) for a in actions])
        self.cat_of = np.array([self.cat_idx[a["cat"]] for a in actions])
        self.w, self.weekend = f("w"), f("weekend")
        self.cooldown, self.dmin, self.dmax = f("cooldown"), f("min"), f("max")
        self.mean, self.sd = f("mean"), f("sd")
        self.optional = np.array([bool(a["optional"]) for a in actions])

        circ = hour_profile(tcfg.get("circadian", {"default": 1}), "circadian")
        self.tod = np.stack([self.profiles[a["profile"]] for a in actions])          # n x 24
        self.circ_on = np.array([bool(a["circadian"]) for a in actions])
        self.circ = circ

        # transition matrix: category affinity x per-action `next` boosts
        nc = len(self.categories)
        A = np.full((nc, nc), float(tcfg.get("default", 1.0)))
        for src, row in (tcfg.get("affinity") or {}).items():
            for dst, v in row.items():
                if src not in self.cat_idx or dst not in self.cat_idx:
                    raise ConfigError(f"affinity {src}->{dst}: unknown category")
                A[self.cat_idx[src], self.cat_idx[dst]] = float(v)
        T = A[self.cat_of][:, self.cat_of].copy()
        for i, a in enumerate(actions):
            for nid, m in (a["next"] or {}).items():
                if nid not in self.idx:
                    raise ConfigError(f"action {a['id']}: next -> unknown action '{nid}'")
                T[i, self.idx[nid]] *= float(m)
            if not a["repeatable"]:
                T[i, i] = 0.0
        self.T = T

        # contexts
        self.contexts = {}
        for name, c in (tcfg.get("contexts") or {}).items():
            mask = np.zeros(self.n)
            for cat in c.get("allow_categories", []):
                mask[self.cat_of == self.cat_idx[cat]] = 1
            for aid in c.get("allow_actions", []):
                mask[self.idx[aid]] = 1
            ex = self.idx[c["exit_action"]]
            mask[ex] = 1
            self.contexts[name] = dict(mask=mask, exit=ex, max=float(c.get("max_minutes", 1e9)))
        self.enter = [a["enter"] for a in actions]
        self.exit = np.array([bool(a["exit"]) for a in actions])
        for a in actions:
            if a["enter"] and a["enter"] not in self.contexts:
                raise ConfigError(f"action {a['id']}: unknown context '{a['enter']}'")

        fallback = "idle_rest" if "idle_rest" in self.idx else self.ids[0]
        self.fallback = self.idx[fallback]

    def summary(self) -> str:
        per_cat = {c: int((self.cat_of == i).sum()) for c, i in self.cat_idx.items()}
        return (f"{self.n} actions in {len(self.categories)} categories "
                f"({len(self.trend_actions)} from trends): {per_cat}")
