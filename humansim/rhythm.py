"""Real daily rhythm from ATUS time diaries (data/populace/atus_rhythms.npz).

Each POPULACE person borrows one real weekday diary and one real weekend diary (by ATUS case id).
For every action category we reshape the catalog's time-of-day pattern toward that person's
diary: an hour where their real diary shows a lot of screen time gets more phone/TV actions, an
hour where they were asleep gets fewer. One diary day is noisy, so it is blended with the
average of all diaries (`blend`: weight of the average; 1 = half person, half average).

    multiplier[h] = ((person[h] + blend * average[h]) / (1 + blend)) / average[h]

clipped to [min_mult, max_mult]. Action categories with no matching diary group are unchanged.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

# catalog category -> diary groups whose minutes say "this kind of activity happens now"
DEFAULT_MAP = {
    "sleep": ["sleep"],
    "work": ["work"],
    "commute": ["travel"],
    "media_screen": ["screen"],
    "phone_apps": ["screen", "leisure", "social"],     # phone use isn't coded in ATUS: free time stands in
    "hobbies": ["leisure", "screen"],
    "idle": ["leisure", "screen"],
    "social": ["social"],
    "shopping": ["shopping"],
    "errands": ["shopping", "travel"],
    "exercise": ["exercise"],
    "eating": ["eating"],
    "household": ["chores"],
    "childcare": ["childcare"],
    "personal_care": ["personal_care"],
}


class Rhythms:
    def __init__(self, path: Path, cat, cfg: dict | None = None):
        cfg = cfg or {}
        d = np.load(path, allow_pickle=False)
        self.ids = d["caseids"].astype("int64")
        self.row = {int(c): i for i, c in enumerate(self.ids)}
        M = d["minutes"].astype(np.float32)                          # people x 24 x groups
        groups = [str(g) for g in d["groups"]]
        cmap = dict(DEFAULT_MAP, **(cfg.get("categories") or {}))
        self.blend = float(cfg.get("blend", 1.0))
        self.lo, self.hi = float(cfg.get("min_mult", 0.05)), float(cfg.get("max_mult", 20.0))
        # one column per mapped catalog category (+ a last column of ones for unmapped)
        self.cols = [c for c in cat.categories if c in cmap]
        gi = {g: i for i, g in enumerate(groups)}
        W = np.zeros((len(groups), len(self.cols)), np.float32)
        for j, c in enumerate(self.cols):
            for g in cmap[c]:
                if g in gi:
                    W[gi[g], j] = 1.0
        self.S = M @ W                                               # people x 24 x cols
        self.avg = self.S.mean(0) + 0.5                              # 24 x cols (+0.5 min: no zeros)
        colidx = {c: j for j, c in enumerate(self.cols)}
        self.action_col = np.array([colidx.get(a["cat"], len(self.cols)) for a in cat.actions])

    def has(self, cid) -> bool:
        try:
            return int(cid) in self.row
        except (TypeError, ValueError):
            return False

    def table(self, weekday_id, weekend_id) -> np.ndarray | None:
        """2 x 24 x (cols+1) multipliers for one person, or None if a diary is missing."""
        if not (self.has(weekday_id) and self.has(weekend_id)):
            return None
        out = []
        for cid in (weekday_id, weekend_id):
            p = self.S[self.row[int(cid)]]
            m = ((p + self.blend * self.avg) / (1 + self.blend)) / self.avg
            out.append(np.concatenate([np.clip(m, self.lo, self.hi), np.ones((24, 1), np.float32)], 1))
        return np.stack(out)
