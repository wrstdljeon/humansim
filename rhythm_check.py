#!/usr/bin/env python3
"""Real vs simulated daily rhythm: does the simulation spend the day like real people do?

    python run.py --users 2000 --days 14            # a run with POPULACE people
    python rhythm_check.py                          # compares output/ with real ATUS diaries
    python rhythm_check.py --runs output /tmp/off   # compare several runs side by side

For each activity (sleep, work, TV and computer, eating, shopping, exercise, socializing, chores,
travel), age group and weekday/weekend, it compares WHEN in the day the minutes fall (timing
miss: share of minutes in the wrong hours, 0% = same shape) and HOW MANY minutes (amount ratio).

The real side uses only diaries that are NOT the simulated people's own donors, so the check
compares the simulation with other real people of the same age, not with its own inputs.
Writes <run>/rhythm_check.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
# simulation category -> diary group (phone apps are not in ATUS, so they are left out)
CAT_TO_GROUP = {"sleep": "sleep", "work": "work", "media_screen": "screen", "eating": "eating",
                "shopping": "shopping", "errands": "shopping", "exercise": "exercise", "social": "social",
                "household": "chores", "commute": "travel"}
GROUPS = ["sleep", "work", "screen", "eating", "shopping", "exercise", "social", "chores", "travel"]
AGE3 = {"18-24": "18-34", "25-34": "18-34", "35-44": "35-54", "45-54": "35-54", "55-64": "55+", "65-74": "55+", "75+": "55+"}


def sim_profile(run: Path):
    """Per user: minutes per (daytype, hour, group), averaged per day; plus the user's age group
    and their own diary ids."""
    ev = pd.read_csv(run / "events.csv", usecols=["user_id", "category", "start", "end"])
    ev = ev[ev.category.isin(CAT_TO_GROUP)]
    t0 = pd.to_datetime(ev.start).min().normalize()
    st = ((pd.to_datetime(ev.start) - t0).dt.total_seconds() / 60).to_numpy()
    en = ((pd.to_datetime(ev.end) - t0).dt.total_seconds() / 60).to_numpy()
    gi = {g: i for i, g in enumerate(GROUPS)}
    g = ev.category.map(CAT_TO_GROUP).map(gi).to_numpy()
    uids, u = np.unique(ev.user_id.to_numpy(), return_inverse=True)
    days = int(np.ceil(en.max() / 1440))
    wd0 = t0.weekday()
    Dd = np.zeros((len(uids), days, 24, len(GROUPS)), np.float32)   # every simulated day
    for d in range(days):
        for h in range(24):
            lo_t, hi_t = d * 1440 + h * 60, d * 1440 + h * 60 + 60
            lo, hi = np.maximum(st, lo_t), np.minimum(en, hi_t)
            m = hi > lo
            np.add.at(Dd, (u[m], d, h, g[m]), (hi - lo)[m])
    isw = np.array([(wd0 + d) % 7 >= 5 for d in range(days)])
    M = np.stack([Dd[:, ~isw].mean(1), Dd[:, isw].mean(1)], 1)
    one_weekday = Dd[:, int(np.argmax(~isw[1:])) + 1]                # one real-length day per person
    # (day 0 starts with everyone asleep at midnight, so the first full weekday after it is used)
    P = {}
    for line in open(run / "personas.jsonl"):
        r = json.loads(line)
        P[r["persona_id"]] = r
    pop = json.loads((run / "population.json").read_text())
    pid = {d["uid"]: d.get("persona_id") for d in pop["users"]}
    rids = {d["uid"]: d.get("rhythm_ids") for d in pop["users"]}
    age, own = [], set()
    for x in uids:
        r = P.get(pid.get(x)) or {}
        a = (r.get("populace") or {}).get("age_band") or (r.get("dimensions") or {}).get("age_bracket")
        age.append(AGE3.get(str(a), "?"))
        own.update(rids.get(x) or [])
    return M, np.array(age), own, one_weekday


def real_profile(npz: Path, exclude: set):
    d = np.load(npz)
    keep = ~np.isin(d["caseids"], np.array(sorted(exclude), dtype="int64")) if exclude else np.ones(len(d["caseids"]), bool)
    groups = [str(x) for x in d["groups"]]
    idx = [groups.index(g) for g in GROUPS]
    M = d["minutes"][keep][:, :, idx].astype(float)
    age = np.array([AGE3.get(a, "?") for a in d["age_band"][keep]])
    return M, age, d["weekend"][keep].astype(int), d["weight"][keep], int(keep.sum())


def wake_hour(day: np.ndarray) -> np.ndarray:
    """First clock hour from 4am on that is mostly awake (people x 24 x groups, sleep = column 0)."""
    order = list(range(4, 24))
    s = day[:, order, 0]
    awake = s < 30
    return np.array(order)[np.where(awake.any(1), awake.argmax(1), len(order) - 1)]


def screen_peak(day: np.ndarray) -> np.ndarray:
    j = GROUPS.index("screen")
    parts = [range(6, 12), range(12, 18), range(18, 23), [23, 0, 1, 2, 3, 4, 5]]
    by = np.stack([day[:, list(h), j].sum(1) for h in parts], 1)
    return np.where(by.sum(1) >= 30, by.argmax(1), 4)


def dist_miss(a: np.ndarray, b: np.ndarray, w=None) -> float:
    cats = np.union1d(np.unique(a), np.unique(b))
    pa = np.array([(a == c).mean() for c in cats])
    w = np.ones(len(b)) if w is None else w
    pb = np.array([w[b == c].sum() for c in cats]) / w.sum()
    return 0.5 * np.abs(pa - pb).sum()


def compare(run: Path, npz: Path):
    S, sage, own, one = sim_profile(run)
    R, rage, rwe, rw, nreal = real_profile(npz, own)
    spread = []
    for a in ["18-34", "35-54", "55+"]:
        ms, mr = sage == a, (rage == a) & (rwe == 0)
        if ms.any() and mr.any():
            spread.append(dict(age=a, wake=dist_miss(wake_hour(one[ms]), wake_hour(R[mr]), rw[mr]),
                               screen_peak=dist_miss(screen_peak(one[ms]), screen_peak(R[mr]), rw[mr])))
    rows = []
    for a in ["18-34", "35-54", "55+"]:
        for we, wname in ((0, "weekday"), (1, "weekend")):
            sm = S[sage == a][:, we].mean(0)                           # 24 x G
            m = (rage == a) & (rwe == we)
            if not m.any() or not (sage == a).any():
                continue
            rm = (R[m] * rw[m, None, None]).sum(0) / rw[m].sum()
            for j, g in enumerate(GROUPS):
                s_tot, r_tot = sm[:, j].sum(), rm[:, j].sum()
                if r_tot < 5:                                          # too little real time to judge
                    continue
                tvd = 0.5 * np.abs(sm[:, j] / max(s_tot, 1e-9) - rm[:, j] / r_tot).sum() if s_tot > 0 else 1.0
                rows.append(dict(age=a, day=wname, activity=g, timing_miss=tvd, sim_min=s_tot, real_min=r_tot))
    return pd.DataFrame(rows), nreal, len(own), pd.DataFrame(spread)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=[str(ROOT / "output")])
    ap.add_argument("--rhythms", default=str(ROOT / "data/populace/atus_rhythms.npz"))
    a = ap.parse_args()
    res = {r: compare(Path(r), Path(a.rhythms)) for r in a.runs}
    L = ["# Real vs simulated daily rhythm (ATUS time diaries)\n",
         "Timing miss = share of an activity's minutes that fall in the wrong hours of the day compared with "
         "real people of the same age (0% = same shape, 100% = no overlap). Amount = simulated minutes / real minutes. "
         "Real side: diaries that are NOT the simulated people's own donors.\n",
         "**People differ like real people?** For one weekday per person: how far the spread of wake-up hours and of "
         "screen-time peaks (morning/afternoon/evening/late/none) is from the real spread (0% = same mix).\n",
         "| run | average timing miss | sleep | work | TV & computer | eating | shopping | median amount ratio | wake-up mix miss | screen-peak mix miss |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r, (D, nreal, nown, Sp) in res.items():
        by = D.groupby("activity").timing_miss.mean()
        ratio = (D.sim_min / D.real_min).median()
        f = lambda g: f"{100 * by.get(g, float('nan')):.0f}%"
        L.append(f"| {r} | **{100 * D.timing_miss.mean():.0f}%** | {f('sleep')} | {f('work')} | {f('screen')} | "
                 f"{f('eating')} | {f('shopping')} | {ratio:.2f} | {100 * Sp.wake.mean():.0f}% | {100 * Sp.screen_peak.mean():.0f}% |")
    for r, (D, nreal, nown, Sp) in res.items():
        L += [f"\n## {r}\n", f"Compared with {nreal:,} real diary days (left out: {nown:,} donor diaries of the "
              f"simulated people).\n", "| age | day | activity | timing miss | simulated min/day | real min/day |",
              "|---|---|---|---|---|---|"]
        for _, x in D.iterrows():
            L.append(f"| {x.age} | {x.day} | {x.activity} | {100 * x.timing_miss:.0f}% | {x.sim_min:.0f} | {x.real_min:.0f} |")
        D.to_csv(Path(r) / "rhythm_check.csv", index=False)
    L += ["\nNotes: phone apps are not coded in ATUS, so phone use is not compared. A simulated person's "
          "day is 14 days of events; a real diary is one day per person, so person-level noise is higher on the real side."]
    out = Path(a.runs[0]) / "rhythm_check.md"
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L[:5 + len(res)]))
    print(f"\nfull report: {out}")


if __name__ == "__main__":
    main()
