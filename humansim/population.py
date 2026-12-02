"""Users: which actions each one inherits, plus personal dwell mean/sd and preferences."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .catalog import Catalog, ConfigError


class User:
    def __init__(self, uid: str, archetype: str, shift: float, n: int):
        self.uid, self.archetype, self.shift = uid, archetype, shift
        self.pref = np.zeros(n)          # 0 = action not inherited
        self.mean = np.ones(n)
        self.sd = np.ones(n)
        self.groups: dict[str, bool] = {}   # adoption decision per group
        self.rejected: set[str] = set()     # optional actions declined at creation
        self.adopted: dict[str, int] = {}   # trend actions -> day adopted
        self.profile_override: dict[str, str] = {}
        self.persona_id: str | None = None      # link to output/personas.jsonl
        self.rhythm_ids: tuple | None = None    # (weekday, weekend) ATUS case ids: real daily rhythm
        self.rhythm = None                      # 2 x 24 x cols multipliers (humansim/rhythm.py)
        self.known: set[str] = set()            # catalog actions already decided for this user
        # runtime state
        self.last_start = None
        self.cur = None
        self.cur_start = 0.0
        self.ctx = None
        self.ctx_since = 0.0
        self.recent: list[int] = []

    # -- derived tables ---------------------------------------------------
    def rebuild(self, cat: Catalog):
        tod = cat.tod.copy()
        for aid, prof in self.profile_override.items():
            tod[cat.idx[aid]] = cat.profiles[prof]
        # chronotype shift with linear interpolation between hours
        h = (np.arange(24) - self.shift) % 24
        h0 = np.floor(h).astype(int)
        fr = h - h0
        h1 = (h0 + 1) % 24
        tod_s = tod[:, h0] * (1 - fr) + tod[:, h1] * fr                # n x 24
        circ_s = cat.circ[h0] * (1 - fr) + cat.circ[h1] * fr           # 24
        circ_mat = np.where(cat.circ_on[:, None], circ_s[None, :], 1.0)
        wd = (cat.w * self.pref)[:, None] * tod_s * circ_mat           # n x 24
        we = wd * cat.weekend[:, None]
        self.base = np.stack([wd.T, we.T])                             # 2 x 24 x n
        if self.rhythm is not None:                                    # real diary: reshape the hours
            self.base = self.base * self.rhythm[:, :, self.rhythm_col]
        s2 = np.log1p((self.sd / self.mean) ** 2)
        self.sigma = np.sqrt(s2)
        self.mu = np.log(self.mean) - s2 / 2

    def has(self, i: int) -> bool:
        return self.pref[i] > 0

    def to_dict(self, cat: Catalog) -> dict:
        acts = {cat.ids[i]: {"mean": round(float(self.mean[i]), 2),
                             "sd": round(float(self.sd[i]), 2),
                             "pref": round(float(self.pref[i]), 4)}
                for i in np.nonzero(self.pref > 0)[0]}
        return dict(uid=self.uid, archetype=self.archetype, shift=round(self.shift, 3),
                    persona_id=self.persona_id, known=sorted(self.known),
                    rhythm_ids=list(self.rhythm_ids) if self.rhythm_ids else None,
                    actions=acts, groups=self.groups, rejected=sorted(self.rejected),
                    adopted=self.adopted, profile_override=self.profile_override)


class Population:
    def __init__(self, cat: Catalog, arch_cfg: dict, rng: np.random.Generator):
        self.cat, self.rng = cat, rng
        self.defaults = arch_cfg.get("defaults", {})
        self.archetypes = arch_cfg["archetypes"]
        self.users: list[User] = []
        self.day = 0

    # -- inheritance rules --------------------------------------------------
    def eligible(self, arch: dict, i: int) -> bool:
        a = self.cat.actions[i]
        if a["cat"] in (arch.get("exclude_categories") or []):
            return False
        return a["id"] not in (arch.get("exclude_actions") or [])

    def adopt_prob(self, arch: dict, i: int) -> float:
        a = self.cat.actions[i]
        opt = arch.get("optional") or {}
        for key in [a["id"], a["group"], *a["tags"]]:
            if key in opt:
                return float(opt[key])
        return float(self.defaults.get("optional_default", 0.25))

    def assign(self, u: User, i: int, pref_mult: float = 1.0):
        """Give user u action i with personal dwell + preference."""
        a, arch, d = self.cat.actions[i], self.archetypes[u.archetype], self.defaults
        cp = (arch.get("category_pref") or {}).get(a["cat"], 1.0)
        ap = (arch.get("action_pref") or {}).get(a["id"], 1.0)
        dm = (arch.get("dwell_mult") or {}).get(a["cat"], 1.0)
        u.pref[i] = cp * ap * pref_mult * self.rng.lognormal(0, d.get("pref_noise_sd", 0.4))
        m = a["mean"] * dm * self.rng.lognormal(0, d.get("dwell_noise_sd", 0.25))
        u.mean[i] = max(m, 0.5)
        u.sd[i] = max(a["sd"] * (m / a["mean"]) * self.rng.lognormal(0, d.get("dwell_noise_sd", 0.25) / 2), 0.2)

    def decide(self, u: User, i: int) -> bool:
        """Should u inherit catalog action i? (respects group decisions)"""
        arch = self.archetypes[u.archetype]
        a = self.cat.actions[i]
        if not self.eligible(arch, i):
            return False
        if not a["optional"]:
            return True
        g = a["group"]
        if g not in u.groups:
            u.groups[g] = bool(self.rng.random() < self.adopt_prob(arch, i))
        if not u.groups[g]:
            u.rejected.add(a["id"])
        return u.groups[g]

    # -- creation / persistence --------------------------------------------
    def generate(self, n_users: int):
        names = list(self.archetypes)
        shares = np.array([self.archetypes[k]["share"] for k in names], float)
        picks = self.rng.choice(len(names), size=n_users, p=shares / shares.sum())
        for k in range(n_users):
            name = names[picks[k]]
            arch = self.archetypes[name]
            shift = arch.get("hour_shift", 0.0) + self.rng.normal(0, self.defaults.get("shift_sd", 0.75))
            u = User(f"u{k:04d}", name, float(shift), self.cat.n)
            self._apply_profile_overrides(u, arch)
            for i, aid in enumerate(self.cat.ids):
                if aid in self.cat.trend_actions:
                    continue                    # arrives later via its trend
                u.known.add(aid)
                if self.decide(u, i):
                    self.assign(u, i)
            u.rebuild(self.cat)
            self.users.append(u)

    def attach_rhythm(self, u: User, ids) -> bool:
        """Give u the real daily rhythm of its ATUS diaries (if rhythms are on and both exist)."""
        R = getattr(self, "rhythms", None)
        if R is None or not ids:
            return False
        t = R.table(*ids)
        if t is None:
            return False
        u.rhythm_ids, u.rhythm, u.rhythm_col = (int(ids[0]), int(ids[1])), t, R.action_col
        return True

    def generate_from_profiles(self, personas: list[dict], profiles: list[dict]):
        """One user per persona. The compiled profile decides archetype, inheritance,
        preferences and dwell; small personal noise keeps duplicate personas distinct.
        POPULACE people with real ATUS diaries get their real daily rhythm instead of a
        chronotype shift (humansim/rhythm.py)."""
        noise = float(self.defaults.get("persona_noise_sd", 0.1))
        for k, (rec, prof) in enumerate(zip(personas, profiles)):
            name = prof["archetype"]
            arch = self.archetypes[name]
            pp = rec.get("populace") or {}
            ids = (pp.get("atus_weekday_id"), pp.get("atus_weekend_id"))
            real = getattr(self, "rhythms", None) is not None and all(self.rhythms.has(x) for x in ids)
            shift = (self.rng.normal(0, 0.3) if real else
                     arch.get("hour_shift", 0.0) + prof["chronotype_shift_hours"] + self.rng.normal(0, 0.3))
            u = User(f"u{k:07d}" if len(personas) > 9999 else f"u{k:04d}", name, float(shift), self.cat.n)
            u.persona_id = rec.get("persona_id")
            if real:
                self.attach_rhythm(u, ids)
            self._apply_profile_overrides(u, arch)
            excl, adopt = set(prof["exclude_actions"]), set(prof["adopt_optional"])
            cp, dm, ov = prof["category_pref"], prof["category_dwell_mult"], prof["action_overrides"]
            for i, aid in enumerate(self.cat.ids):
                a = self.cat.actions[i]
                if aid in self.cat.trend_actions:
                    continue
                u.known.add(aid)
                if not self.eligible(arch, i) or aid in excl:
                    continue
                if a["optional"] and aid not in adopt:
                    u.rejected.add(aid)
                    continue
                o = ov.get(aid, {})
                acp = (arch.get("category_pref") or {}).get(a["cat"], 1.0)
                adm = (arch.get("dwell_mult") or {}).get(a["cat"], 1.0)
                u.pref[i] = acp * cp.get(a["cat"], 1.0) * o.get("pref", 1.0) * self.rng.lognormal(0, noise)
                if u.pref[i] <= 0:
                    continue
                m = o.get("mean", a["mean"] * adm * dm.get(a["cat"], 1.0)) * self.rng.lognormal(0, noise)
                u.mean[i] = max(m, 0.5)
                u.sd[i] = max(o.get("sd", a["sd"] * m / a["mean"]), 0.2)
            u.rebuild(self.cat)
            self.users.append(u)

    def _apply_profile_overrides(self, u: User, arch: dict):
        for key, prof in (arch.get("profile_overrides") or {}).items():
            if prof not in self.cat.profiles:
                raise ConfigError(f"archetype {u.archetype}: unknown profile '{prof}'")
            if key in self.cat.idx:
                u.profile_override[key] = prof
            elif key in self.cat.cat_idx:
                for i in np.nonzero(self.cat.cat_of == self.cat.cat_idx[key])[0]:
                    u.profile_override.setdefault(self.cat.ids[i], prof)
            else:
                raise ConfigError(f"archetype {u.archetype}: override key '{key}' unknown")

    def save(self, path: Path):
        data = dict(day=self.day, users=[u.to_dict(self.cat) for u in self.users])
        path.write_text(json.dumps(data, indent=1))

    def load(self, path: Path) -> list[str]:
        """Load a saved population; reconcile against the CURRENT catalog.
        New catalog actions get an inheritance decision; removed ones drop."""
        data = json.loads(Path(path).read_text())
        self.day = int(data.get("day", 0))
        notes = []
        for d in data["users"]:
            if d["archetype"] not in self.archetypes:
                raise ConfigError(f"{d['uid']}: archetype '{d['archetype']}' no longer exists")
            u = User(d["uid"], d["archetype"], float(d["shift"]), self.cat.n)
            u.groups, u.rejected = dict(d["groups"]), set(d["rejected"])
            u.persona_id = d.get("persona_id")
            if d.get("rhythm_ids"):
                self.attach_rhythm(u, d["rhythm_ids"])
            u.adopted = {k: int(v) for k, v in d.get("adopted", {}).items()}
            u.profile_override = {k: v for k, v in d.get("profile_override", {}).items() if k in self.cat.idx}
            for aid, p in d["actions"].items():
                if aid in self.cat.idx:
                    i = self.cat.idx[aid]
                    u.pref[i], u.mean[i], u.sd[i] = p["pref"], p["mean"], p["sd"]
            known = set(d.get("known") or []) | set(d["actions"]) | u.rejected | set(u.adopted)
            for i, aid in enumerate(self.cat.ids):
                if aid in known or aid in self.cat.trend_actions:
                    continue
                known.add(aid)
                if self.decide(u, i):               # brand-new catalog action
                    self.assign(u, i)
                    notes.append(f"{u.uid} inherited new action {aid}")
            u.known = {a for a in known if a in self.cat.idx}
            u.rebuild(self.cat)
            self.users.append(u)
        return notes

    def apply_overrides(self, ov: dict):
        by_id = {u.uid: u for u in self.users}
        for uid, spec in (ov.get("users") or {}).items():
            u = by_id.get(uid)
            if u is None:
                raise ConfigError(f"user_overrides: unknown user {uid}")
            for aid in spec.get("add", []):
                self.assign(u, self.cat.idx[aid])
            for aid in spec.get("remove", []):
                u.pref[self.cat.idx[aid]] = 0
            for aid, dw in (spec.get("dwell") or {}).items():
                i = self.cat.idx[aid]
                u.mean[i], u.sd[i] = float(dw["mean"]), float(dw["sd"])
            for aid, p in (spec.get("pref") or {}).items():
                u.pref[self.cat.idx[aid]] = float(p)
            u.rebuild(self.cat)

    def sample_dwell(self, u: User, i: int) -> float:
        d = math.exp(u.mu[i] + u.sigma[i] * self.rng.standard_normal())
        return float(min(max(d, self.cat.dmin[i]), self.cat.dmax[i]))
