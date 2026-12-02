"""Summaries + sanity checks from the event log."""
from __future__ import annotations

import csv
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

DAY = 1440.0


def write_events_csv(path: Path, ev, cat, pop, start_date: str, start_day: int = 0):
    t0 = datetime.fromisoformat(str(start_date)) + timedelta(days=start_day)
    order = np.lexsort((ev["start"], ev["uid"]))
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["user_id", "archetype", "action", "category", "start", "end", "dwell_min"])
        for j in order:
            u = pop.users[ev["uid"][j]]
            a = ev["act"][j]
            s, e = ev["start"][j], ev["end"][j]
            w.writerow([u.uid, u.archetype, cat.ids[a], cat.actions[a]["cat"],
                        (t0 + timedelta(minutes=float(s))).strftime("%Y-%m-%d %H:%M"),
                        (t0 + timedelta(minutes=float(e))).strftime("%Y-%m-%d %H:%M"),
                        round(float(e - s), 1)])


def build_report(out: Path, ev, cat, pop, eng, days: int, weekday0: int) -> str:
    users = pop.users
    arch_of = np.array([u.archetype for u in users])
    archs = sorted(set(arch_of))
    n_cat = len(cat.categories)
    dur = ev["end"] - ev["start"]
    ev_cat = cat.cat_of[ev["act"]]
    ev_arch = arch_of[ev["uid"]]
    lines = []
    P = lines.append

    P(f"# Simulation summary\n")
    P(f"- Users: {len(users)}  |  Days: {days}  |  Events: {len(dur):,}  |  Actions in catalog: {cat.n}")
    cnt = Counter(arch_of)
    P("- Archetypes: " + ", ".join(f"{a} {cnt[a]}" for a in archs))
    avg_set = np.mean([(u.pref > 0).sum() for u in users])
    P(f"- Avg actions inherited per user: {avg_set:.1f}\n")

    # ---- hours/day by category x archetype
    P("## Hours per day by category and archetype\n")
    hdr = "| category | " + " | ".join(archs) + " |"
    P(hdr); P("|" + "---|" * (len(archs) + 1))
    rows_csv = []
    for ci, c in enumerate(cat.categories):
        row = []
        for a in archs:
            m = (ev_cat == ci) & (ev_arch == a)
            row.append(dur[m].sum() / 60 / (cnt[a] * days))
        rows_csv.append([c] + [round(x, 3) for x in row])
        P(f"| {c} | " + " | ".join(f"{x:.2f}" for x in row) + " |")
    with open(out / "category_hours_by_archetype.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["category"] + archs); w.writerows(rows_csv)

    # ---- sanity checks
    P("\n## Sanity checks\n")
    day_idx = (ev["start"] // DAY).astype(int)
    wkend = ((weekday0 + day_idx) % 7) >= 5
    sl = cat.cat_idx["sleep"]
    sleep_h = dur[ev_cat == sl].sum() / 60 / (len(users) * days)
    P(f"- Avg sleep: {sleep_h:.2f} h/day (US adults ~8.8 h incl. naps per ATUS)")
    for meal in ("breakfast", "lunch", "dinner"):
        if meal in cat.idx:
            c = (ev["act"] == cat.idx[meal]).sum() / (len(users) * days)
            P(f"- {meal}: {c:.2f} per user-day")
    wk = cat.cat_idx["work"]
    for a in ("office_worker", "remote_worker", "shift_worker"):
        if a in cnt:
            m = (ev_cat == wk) & (ev_arch == a) & ~wkend
            n_wd = sum(1 for d in range(days) if (weekday0 + d) % 7 < 5)
            P(f"- {a} work on weekdays: {dur[m].sum() / 60 / (cnt[a] * max(n_wd, 1)):.2f} h/day")
    ph = cat.cat_idx["phone_apps"]
    P(f"- Phone apps overall: {dur[ev_cat == ph].sum() / 60 / (len(users) * days):.2f} h/day")

    # ---- hourly category share (weekdays)
    P("\n## Weekday hour-by-hour: top activity category (share of population)\n")
    grid = np.zeros((24, n_cat))
    for s, e, c, wke in zip(ev["start"], ev["end"], ev_cat, wkend):
        if wke:
            continue
        t = s
        while t < e:
            nxt = min(e, (t // 60 + 1) * 60)
            grid[int((t / 60) % 24), c] += nxt - t
            t = nxt
    share = grid / np.maximum(grid.sum(1, keepdims=True), 1e-9)
    P("| hour | #1 | #2 | #3 |"); P("|---|---|---|---|")
    with open(out / "weekday_hourly_category_share.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["hour"] + cat.categories)
        for h in range(24):
            w.writerow([h] + [round(x, 4) for x in share[h]])
            top = np.argsort(-share[h])[:3]
            P(f"| {h:02d}:00 | " + " | ".join(f"{cat.categories[i]} {share[h, i]:.0%}" for i in top) + " |")

    # ---- top transitions
    P("\n## Most common transitions\n")
    order = np.lexsort((ev["start"], ev["uid"]))
    u_s, a_s = ev["uid"][order], ev["act"][order]
    same = u_s[1:] == u_s[:-1]
    pairs = Counter(zip(a_s[:-1][same], a_s[1:][same]))
    for (a, b), n in pairs.most_common(15):
        P(f"- {cat.ids[a]} → {cat.ids[b]}: {n:,}")

    # ---- top apps
    P("\n## Phone app minutes per user-day (users who have the app)\n")
    rows = []
    for i in np.nonzero(cat.cat_of == ph)[0]:
        holders = sum(1 for u in users if u.pref[i] > 0)
        mins = dur[ev["act"] == i].sum()
        if holders:
            rows.append((cat.ids[i], holders, mins / (holders * days)))
    for aid, h, m in sorted(rows, key=lambda r: -r[1] * r[2])[:12]:
        P(f"- {aid}: {h} users, {m:.1f} min/day")

    # ---- trends
    if eng.trend_log:
        P("\n## Trends\n")
        with open(out / "trend_log.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(eng.trend_log[0]))
            w.writeheader(); w.writerows(eng.trend_log)
        for tr in sorted({r["trend"] for r in eng.trend_log}):
            rs = [r for r in eng.trend_log if r["trend"] == tr]
            if rs[0]["share"] is not None:
                P(f"- **{tr}** adopter share by day: " +
                  ", ".join(f"d{r['day']}:{r['share']:.1%}" for r in rs))
                i = cat.idx[rs[0]["action"]]
                by = Counter(u.archetype for u in users if u.pref[i] > 0)
                P(f"  - adopters by archetype at end: " +
                  ", ".join(f"{a} {by[a]}/{cnt[a]}" for a in archs))
            else:
                P(f"- **{tr}** drift applied daily to {rs[-1]['adopters']} users")

    text = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(text)
    return text
