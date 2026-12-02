"""Discrete-event semi-Markov engine.

Each user is always "in" one action. When its dwell time ends, the user
picks the next action with probability proportional to

    base[weekend][hour] (= w * pref * time-of-day * weekend * circadian)
  * T[current, :]       (= category affinity * action `next` boosts)
  masked by cooldowns and the current context,

then samples a dwell time from its OWN lognormal(mean, sd) for that action.
Global day-tick events run trends (new behaviors spreading, habits drifting).
"""
from __future__ import annotations

import heapq
import itertools
from datetime import date

import numpy as np

from .catalog import Catalog
from .population import Population, User

DAY = 1440.0


class Engine:
    def __init__(self, cat: Catalog, pop: Population, sim_cfg: dict, bridge=None):
        self.cat, self.pop, self.rng = cat, pop, pop.rng
        self.bridge = bridge
        self.trends = sim_cfg.get("trends", []) or []
        self.days = int(sim_cfg["days"])
        self.start_day = pop.day                        # absolute day (continuation)
        # calendar continues across runs: day 15 of the population is start_date + 14 days
        self.weekday0 = (date.fromisoformat(str(sim_cfg["start_date"])).weekday() + self.start_day) % 7
        self.q: list = []
        self.seq = itertools.count()
        # event log as parallel lists (fast); converted to arrays at the end
        self.e_uid, self.e_act, self.e_start, self.e_end = [], [], [], []
        self.trend_log: list[dict] = []

    # ------------------------------------------------------------------
    def push(self, t, uid):
        heapq.heappush(self.q, (t, next(self.seq), uid))

    def is_weekend(self, t) -> int:
        return int((self.weekday0 + int(t // DAY)) % 7 >= 5)

    def start(self, u: User, i: int, t: float):
        u.cur, u.cur_start = i, t
        u.last_start[i] = t
        ctx = self.cat.enter[i]
        if ctx:
            u.ctx, u.ctx_since = ctx, t
        if self.cat.exit[i]:
            u.ctx = None

    def choose(self, u: User, t: float) -> int:
        h = int((t / 60.0) % 24)
        wts = u.base[self.is_weekend(t), h] * self.cat.T[u.cur]
        wts = np.where((t - u.last_start) < self.cat.cooldown, 0.0, wts)
        if u.ctx is not None:
            c = self.cat.contexts[u.ctx]
            wts = wts * c["mask"]
            if t - u.ctx_since > c["max"]:              # overstayed: force exit
                wts[c["exit"]] = max(wts[c["exit"]], 1.0) * 1e4
        s = wts.sum()
        if s <= 0:
            return self.cat.fallback
        return int(np.searchsorted(np.cumsum(wts), self.rng.random() * s, side="right"))

    # ------------------------------------------------------------------
    def run(self):
        cat, pop = self.cat, self.pop
        end = self.days * DAY
        sleep = cat.idx.get("sleep_night", cat.fallback)
        for k, u in enumerate(pop.users):
            u.last_start = np.full(cat.n, -1e9)
            u.ctx = None
            u.recent = []
            self.start(u, sleep, 0.0)                   # everyone starts asleep at 00:00
            rem = max(30.0, pop.sample_dwell(u, sleep) - self.rng.uniform(30, 150))
            self.push(rem, k)
        for d in range(self.days):
            self.push(d * DAY - 1e-6 if d else -1.0, -1)  # day ticks (before user events)

        while self.q:
            t, _, k = heapq.heappop(self.q)
            if t >= end:
                break
            if k < 0:
                self.day_tick(self.start_day + int(round(max(t, 0) / DAY)))
                continue
            u = pop.users[k]
            self.e_uid.append(k); self.e_act.append(u.cur)
            self.e_start.append(u.cur_start); self.e_end.append(t)
            u.recent.append(u.cur)
            if len(u.recent) > 12:
                del u.recent[0]
            nxt = self.choose(u, t)
            self.start(u, nxt, t)
            dwell = pop.sample_dwell(u, nxt)
            if self.bridge is not None and self.bridge.wants(u, nxt):
                dwell = self.agent_session(u, nxt, t, dwell)
            self.push(t + dwell, k)

        for k, u in enumerate(pop.users):             # close open actions at end
            self.e_uid.append(k); self.e_act.append(u.cur)
            self.e_start.append(u.cur_start); self.e_end.append(end)
        pop.day = self.start_day + self.days
        return dict(uid=np.array(self.e_uid), act=np.array(self.e_act),
                    start=np.array(self.e_start), end=np.array(self.e_end))

    def agent_session(self, u, i, t, dwell):
        """Hand this moment to a real web/app agent; sim clock is paused meanwhile."""
        outcome, wall, rec = self.bridge.run_session(u, i, t)
        eff = self.bridge.effects_for(i, outcome, rec["status"])
        for aid, m in (eff.get("pref_mult") or {}).items():
            u.pref[self.cat.idx[aid]] *= float(m)
        if eff:
            u.rebuild(self.cat)
        spec = self.bridge.triggers[i]
        if wall and spec.get("dwell_source") == "agent_wall_clock":
            dwell = max(1.0, wall / 60.0 * float(spec.get("wall_clock_scale", 1.0)))
        rec["applied_effects"] = eff
        return dwell

    # ------------------------------------------------------------------
    def day_tick(self, day: int):
        cat, pop = self.cat, self.pop
        for tr in self.trends:
            kind = tr.get("type", "adoption")
            if kind == "adoption":
                if day < tr.get("launch_day", 0):
                    continue
                aid = tr["action"]["id"] if "action" in tr else tr["target"]
                i = cat.idx[aid]
                elig = [u for u in pop.users if pop.eligible(pop.archetypes[u.archetype], i)]
                adopters = [u for u in elig if u.has(i)]
                share = len(adopters) / max(len(elig), 1)
                p, q = tr.get("p", {}), float(tr.get("q", 0.0))
                ab = float(tr.get("abandon_per_day", 0.0))
                new, dropped = 0, 0
                for u in elig:
                    if u.has(i):
                        if ab and self.rng.random() < ab:
                            u.pref[i] = 0; u.rebuild(cat); dropped += 1
                        continue
                    prob = float(p.get(u.archetype, p.get("default", 0.0))) + q * share
                    if self.rng.random() < prob:
                        pop.assign(u, i)
                        for sid, m in (tr.get("substitutes") or {}).items():
                            u.pref[cat.idx[sid]] *= float(m)
                        u.adopted[aid] = day
                        u.rebuild(cat); new += 1
                total = sum(u.has(i) for u in elig)
                self.trend_log.append(dict(day=day, trend=tr["id"], action=aid, new=new,
                                           dropped=dropped, adopters=total,
                                           share=round(total / max(len(elig), 1), 4)))
            elif kind == "drift":
                if not (tr.get("start_day", 0) <= day <= tr.get("end_day", 10**9)):
                    continue
                i = cat.idx[tr["target"]]
                f = float(tr["daily_factor"])
                n = 0
                for u in pop.users:
                    if u.has(i):
                        u.pref[i] *= f; u.rebuild(cat); n += 1
                self.trend_log.append(dict(day=day, trend=tr["id"], action=tr["target"],
                                           new=0, dropped=0, adopters=n, share=None))
