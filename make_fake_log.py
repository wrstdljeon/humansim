#!/usr/bin/env python3
"""Write a pretend app event log from a hidden 'truth' rulebook.

For testing calibrate.py before you have real data. The output has exactly the
columns a real app logger would send (see humansim/appmodel.py).

    python make_fake_log.py                                   # 3,000 users, 35 days
    python make_fake_log.py --prices 4.99,6.99                # include a real price test
    python make_fake_log.py --days 70 --install-days 60 --prices 4.99 --change trial_days=7 --change-day 30
    python make_fake_log.py --truth config/apps/demo_truth.yaml --users 5000 --out data/fake.csv
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from humansim.appmodel import (DAY, AppSim, apply_overrides, load_rulebook, load_schema, new_users,
                               parse_overrides, write_log)  # noqa: E402
from humansim.catalog import ConfigError  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--truth", default=str(ROOT / "config/apps/demo_truth.yaml"))
    ap.add_argument("--config", default=str(ROOT / "config"))
    ap.add_argument("--users", type=int, default=3000)
    ap.add_argument("--days", type=int, default=35, help="log length in days")
    ap.add_argument("--install-days", type=int, default=28, help="installs spread over the first N days")
    ap.add_argument("--prices", default="4.99,6.99", help="comma list; users are split evenly (a price test)")
    ap.add_argument("--change", action="append", default=[],
                    help="key=value applied to users who install on/after --change-day (tests outcome_test.py)")
    ap.add_argument("--change-day", type=int, help="day the fake change ships")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=str(ROOT / "data/fake_caloriepeek_events.csv"))
    a = ap.parse_args()
    try:
        rb = load_rulebook(Path(a.truth))
        sim = AppSim(rb, load_schema(Path(a.config)))
    except ConfigError as e:
        raise SystemExit(f"CONFIG ERROR: {e}")
    prices = [float(x) for x in a.prices.split(",")] if a.prices else None
    users = new_users(a.users, a.days, a.seed, prices, a.install_days)
    if a.change and a.change_day is not None:
        cut = a.change_day * DAY
        old = [u for u in users if u["install_t"] < cut]
        new = [u for u in users if u["install_t"] >= cut]
        sim2 = AppSim(apply_overrides(rb, parse_overrides(a.change)), sim.schema)
        rows = sim.simulate(old, seed=a.seed) + sim2.simulate(new, seed=a.seed + 1)
        print(f"fake change {a.change} for the {len(new):,} users installing on/after day {a.change_day}")
    else:
        rows = sim.simulate(users, seed=a.seed)
    write_log(rows, Path(a.out))
    print(f"wrote {len(rows):,} events for {a.users:,} users over {a.days} days -> {a.out}")
    print("(FAKE data from a hidden rulebook, for testing calibrate.py only)")


if __name__ == "__main__":
    main()
