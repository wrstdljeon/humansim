"""In-app behavior model: a rulebook (YAML of numbers) + a simulator that writes
the same event log a real app would, + metrics computed the same way for both.

Because simulated and real users produce the same log format, the same code
measures both, and calibrate.py can fit the rulebook to a real log and check
the result on users it didn't see.

Event log columns (CSV): device_id, timestamp, event, screen, source, price
  event   app_open | screen_view | purchased | app_background
  screen  screen name for screen_view (paywall included)
  source  why the paywall showed: photo (tapped a Pro feature) | settings | blocked (trial over)
  price   paywall price, on paywall screen_view and purchased rows
"""
from __future__ import annotations

import copy
import csv
import math
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import yaml

from humansim.catalog import ConfigError

DAY = 86400
BASE_DATE = datetime(2026, 9, 1)
BLOCKS = {"5-9": (5, 9), "9-12": (9, 12), "12-15": (12, 15), "15-18": (15, 18),
          "18-22": (18, 22), "22-5": (22, 29)}          # 29 = 5am next day
EVENT_COLS = ["device_id", "timestamp", "event", "screen", "source", "price"]


# ------------------------------------------------------------------ rulebook io
def val(x):
    """A rulebook number is either a plain number or {value, low, high, source, n}."""
    return x["value"] if isinstance(x, dict) and "value" in x else x


def load_rulebook(path: Path) -> dict:
    with open(path) as f:
        rb = yaml.safe_load(f)
    check_rulebook(rb)
    return rb


def save_rulebook(rb: dict, path: Path, header: str = ""):
    path.parent.mkdir(parents=True, exist_ok=True)
    txt = yaml.safe_dump(rb, sort_keys=False, allow_unicode=True, width=110)
    path.write_text((header.rstrip() + "\n\n" if header else "") + txt)


def check_rulebook(rb: dict):
    for k in ("screens", "transitions", "usage", "retention", "paywall", "start_screen", "trial_days"):
        if k not in rb:
            raise ConfigError(f"rulebook: missing '{k}'")
    screens = set(rb["screens"])
    if "paywall" not in screens:
        raise ConfigError("rulebook: needs a 'paywall' screen")
    if rb["start_screen"] not in screens:
        raise ConfigError(f"rulebook: start_screen '{rb['start_screen']}' is not a screen")
    for frm, row in rb["transitions"].items():
        if frm not in screens:
            raise ConfigError(f"rulebook transitions: unknown screen '{frm}'")
        for to, p in row["probs"].items():
            if to != "end" and to not in screens:
                raise ConfigError(f"rulebook transitions {frm}: unknown screen '{to}'")
            if p < 0:
                raise ConfigError(f"rulebook transitions {frm}->{to}: negative probability")
    for s in screens - {"paywall"}:
        if s not in rb["transitions"]:
            raise ConfigError(f"rulebook transitions: no row for screen '{s}'")
    if set(rb["usage"]["hour_blocks"]["probs"]) - set(BLOCKS):
        raise ConfigError(f"rulebook hour_blocks: blocks must be from {list(BLOCKS)}")


def lognormal_params(mean: float, sd: float) -> tuple[float, float]:
    mean, sd = max(mean, 0.5), max(sd, 0.05)
    s2 = math.log(1 + (sd / mean) ** 2)
    return math.log(mean) - s2 / 2, math.sqrt(s2)


def lognormal_mean_sd(mu: float, sigma: float) -> tuple[float, float]:
    m = math.exp(mu + sigma ** 2 / 2)
    return m, m * math.sqrt(math.exp(sigma ** 2) - 1)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def logit(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def retention_b(day1: float, day7: float) -> float:
    return max(0.0, math.log(max(day1, 1e-4) / max(day7, 1e-4)) / math.log(7))


# ------------------------------------------------------------------ personas
_PERSONA_CACHE: dict = {}


def sample_dims(schema, n: int, seed: int) -> list[dict]:
    """Persona dimensions for n users (cached: sampling 500+ attributes is the slow part)."""
    key = (id(schema), n, seed)
    if key not in _PERSONA_CACHE:
        rng = np.random.default_rng((seed, 7))
        _PERSONA_CACHE[key] = [schema.sample(rng, f"u{i}")["dimensions"] for i in range(n)]
    return _PERSONA_CACHE[key]


class PersonaTerms:
    """Per-user paywall terms from personas: persona effect (centered on the
    population mean, so `constant` stays the population-average log-odds),
    price sensitivity, and a personal-taste draw."""

    def __init__(self, rb: dict, schema, n: int, seed: int):
        pw = rb["paywall"]
        rng = np.random.default_rng((seed, 8))
        sens_by = pw.get("price_sensitivity_by", {})
        eff = np.zeros(n)
        sens = np.ones(n)
        self.dims = [None] * n
        if schema is not None:
            for i, d in enumerate(sample_dims(schema, n, seed)):
                self.dims[i] = d
                eff[i] = sum(float(tbl.get(d.get(attr), 0.0))
                             for attr, tbl in (pw.get("persona_effects") or {}).items())
                sens[i] = float(sens_by.get(d.get("price_sensitivity"), 1.0))
        self.effect = eff - eff.mean()
        self.sens = sens / sens.mean()           # average sensitivity = 1
        self.taste = rng.normal(0, float(pw.get("taste_sd", 0.0)), n)

    def spread_var(self, rb: dict) -> float:
        return float(np.var(self.effect)) + float(rb["paywall"].get("taste_sd", 0.0)) ** 2


def attenuation(var: float) -> float:
    """Average of sigmoid(c + noise) is about sigmoid(c / k): converting between a
    population-average rate (what people and logs report) and a per-person constant."""
    return math.sqrt(1 + math.pi * var / 8)


# ------------------------------------------------------------------ simulator
class AppSim:
    def __init__(self, rb: dict, schema=None):
        check_rulebook(rb)
        self.rb = rb
        self.schema = schema
        self.screens = rb["screens"]
        self.dwell = {s: lognormal_params(val(sp["dwell"]["mean"]), val(sp["dwell"]["sd"]))
                      for s, sp in self.screens.items()}
        self.trans = {}
        for frm, row in rb["transitions"].items():
            names = list(row["probs"])
            p = np.array([float(row["probs"][k]) for k in names])
            self.trans[frm] = (names, p / p.sum())
        u = rb["usage"]
        self.spd = max(1.0, float(val(u["sessions_per_active_day"])))
        self.shape = float(u.get("user_variation_shape", 3))
        hb = u["hour_blocks"]["probs"]
        self.blocks = list(hb)
        bp = np.array([float(hb[b]) for b in self.blocks])
        self.block_p = bp / bp.sum()
        r = rb["retention"]
        self.r1, self.r7 = float(val(r["day1"])), float(val(r["day7"]))
        self.b = retention_b(self.r1, self.r7)
        self.sub_mult = float(val(r["subscriber_multiplier"]))
        self.post_mult = float(val(r["post_trial_multiplier"]))
        self.max_daily = float(r.get("max_daily", 0.95))
        pw = rb["paywall"]
        self.c = float(val(pw["constant"]))
        self.b_meals = float(val(pw["meals_effect"]))
        self.b_blocked = float(val(pw["blocked_effect"]))
        self.b_price = float(val(pw["price_coef"]))
        self.ref = float(rb.get("reference_price", rb.get("price", 1.0)))
        self.trial = int(rb["trial_days"])

    def p_return(self, d: int, sub: bool) -> float:
        p = self.r1 * d ** (-self.b)
        p *= self.sub_mult if sub else (self.post_mult if d >= self.trial else 1.0)
        return min(p, self.max_daily)

    def simulate(self, users: list[dict], seed: int = 0) -> list[tuple]:
        """users: dicts with device_id, install_t (seconds since BASE_DATE),
        obs_end (seconds), price. Returns event rows (device_id, t, event, screen, source, price)."""
        terms = PersonaTerms(self.rb, self.schema, len(users), seed)
        rows: list[tuple] = []
        default_price = float(self.rb.get("price", self.ref))
        for i, u in enumerate(users):
            rng = np.random.default_rng((seed, 11, i))
            st = dict(sub=False, meals=0, price=float(u.get("price") or default_price),
                      eff=terms.effect[i] + terms.taste[i], sens=terms.sens[i])
            rate_extra = rng.gamma(self.shape, (self.spd - 1) / self.shape) if self.spd > 1 else 0.0
            d0 = int(u["install_t"] // DAY)
            last_end = -1.0
            for d in range(0, 400):
                day_start = (d0 + d) * DAY
                if day_start >= u["obs_end"]:
                    break
                if d > 0 and rng.random() >= self.p_return(d, st["sub"]):
                    continue
                n = 1 + rng.poisson(rate_extra)
                times = []
                for _ in range(n):
                    lo, hi = BLOCKS[self.blocks[rng.choice(len(self.blocks), p=self.block_p)]]
                    times.append(day_start + (lo + rng.random() * (hi - lo)) * 3600)
                if d == 0:
                    times = [u["install_t"]] + [t for t in times[1:] if t > u["install_t"]]
                for t in sorted(times):
                    if t >= u["obs_end"] or t <= last_end + 60:
                        continue
                    last_end = self._session(rows, rng, u["device_id"], t, d, st)
        return rows

    def _dwell(self, rng, screen):
        mu, s = self.dwell[screen]
        return float(np.clip(rng.lognormal(mu, s), 1, 1800))

    def _session(self, rows, rng, dev, t, d, st) -> float:
        rows.append((dev, t, "app_open", "", "", ""))
        blocked = (not st["sub"]) and d >= self.trial
        screen, src = ("paywall", "blocked") if blocked else (self.rb["start_screen"], "")
        for _ in range(40):
            if screen == "paywall":
                rows.append((dev, t, "screen_view", "paywall", src, st["price"]))
                dw = self._dwell(rng, "paywall")
                util = (self.c + self.b_meals * math.log1p(st["meals"]) + self.b_blocked * blocked
                        + self.b_price * math.log(st["price"] / self.ref) * st["sens"] + st["eff"])
                if rng.random() < sigmoid(util):
                    rows.append((dev, t + 0.8 * dw, "purchased", "", src, st["price"]))
                    st["sub"], blocked = True, False
                    nxt = "log_photo" if src == "photo" and "log_photo" in self.screens else self.rb["start_screen"]
                else:
                    nxt = "end" if blocked else self.rb["start_screen"]
                t += dw
                src = ""
                if nxt == "end":
                    break
                screen = nxt
                continue
            if self.screens[screen].get("requires_pro") and not st["sub"]:
                screen, src = "paywall", "photo"
                continue
            rows.append((dev, t, "screen_view", screen, "", ""))
            if self.screens[screen].get("logs_meal"):
                st["meals"] += 1
            t += self._dwell(rng, screen)
            names, p = self.trans[screen]
            nxt = names[rng.choice(len(names), p=p)]
            if nxt == "end":
                break
            if nxt == "paywall":
                src = "settings"
            screen = nxt
        rows.append((dev, t, "app_background", "", "", ""))
        return t


# ------------------------------------------------------------------ log io
def ts_str(t: float) -> str:
    return (BASE_DATE + timedelta(seconds=float(t))).strftime("%Y-%m-%dT%H:%M:%S")


def write_log(rows: list[tuple], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: (r[1], r[0]))
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(EVENT_COLS)
        for dev, t, ev, scr, src, price in rows:
            w.writerow([dev, ts_str(t), ev, scr, src, price])


class EventLog:
    """A parsed log: per-device ordered events, with times in seconds since the
    midnight before the first event."""

    def __init__(self, by_dev: dict[str, list[tuple]], obs_end: float, base: datetime):
        self.by_dev, self.obs_end, self.base = by_dev, obs_end, base

    @classmethod
    def read(cls, path: Path) -> "EventLog":
        raw = []
        with open(path, newline="") as f:
            r = csv.DictReader(f)
            missing = {"device_id", "timestamp", "event"} - set(r.fieldnames or [])
            if missing:
                raise ConfigError(f"event log {path}: missing columns {sorted(missing)}")
            for row in r:
                raw.append(row)
        if not raw:
            raise ConfigError(f"event log {path} is empty")
        times = [datetime.fromisoformat(x["timestamp"].replace("Z", "")) for x in raw]
        base = datetime.combine(min(times).date(), datetime.min.time())
        by_dev: dict[str, list[tuple]] = defaultdict(list)
        for x, tm in zip(raw, times):
            pr = x.get("price") or ""
            by_dev[x["device_id"]].append(((tm - base).total_seconds(), x["event"], x.get("screen") or "",
                                           x.get("source") or "", float(pr) if pr else None))
        for v in by_dev.values():
            v.sort(key=lambda e: e[0])
        last = max(times)
        obs_end = (datetime.combine(last.date(), datetime.min.time()) + timedelta(days=1) - base).total_seconds()
        return cls(dict(by_dev), obs_end, base)

    @classmethod
    def from_rows(cls, rows: list[tuple], obs_end: float) -> "EventLog":
        by_dev: dict[str, list[tuple]] = defaultdict(list)
        for dev, t, ev, scr, src, price in rows:
            by_dev[dev].append((t, ev, scr, src, float(price) if price != "" else None))
        for v in by_dev.values():
            v.sort(key=lambda e: e[0])
        return cls(dict(by_dev), obs_end, BASE_DATE)

    def subset(self, devs) -> "EventLog":
        return EventLog({d: self.by_dev[d] for d in devs}, self.obs_end, self.base)

    def users(self) -> list[dict]:
        """Who to re-simulate: same install time, same observation window, same price arm."""
        out = []
        for dev, evs in self.by_dev.items():
            price = next((e[4] for e in evs if e[4] is not None), None)
            out.append(dict(device_id=dev, install_t=evs[0][0], obs_end=self.obs_end, price=price))
        return out

    def sessions(self, dev):
        """Yield (day_offset_from_install, [events]) per session."""
        evs = self.by_dev[dev]
        d0 = int(evs[0][0] // DAY)
        cur = None
        for e in evs:
            if e[1] == "app_open":
                if cur:
                    yield int(cur[0][0] // DAY) - d0, cur
                cur = [e]
            elif cur is not None:
                cur.append(e)
                if e[1] == "app_background":
                    yield int(cur[0][0] // DAY) - d0, cur
                    cur = None
        if cur:
            yield int(cur[0][0] // DAY) - d0, cur


# ------------------------------------------------------------------ metrics
def metrics(log: EventLog) -> dict:
    """The same numbers for a real or a simulated log."""
    n1 = a1 = n7 = a7 = nc = c7 = 0
    rev7 = 0.0
    sess = act_days = 0
    lens = []
    views = defaultdict(int)
    pw_views = pw_buys = 0
    for dev, evs in log.by_dev.items():
        d0 = int(evs[0][0] // DAY)
        days = set()
        bought_day = None
        bought_price = 0.0
        for d, s in log.sessions(dev):
            days.add(d)
            sess += 1
            if s[-1][1] == "app_background":
                lens.append(s[-1][0] - s[0][0])
            for e in s:
                if e[1] == "screen_view":
                    views[e[2]] += 1
                    if e[2] == "paywall":
                        pw_views += 1
                elif e[1] == "purchased":
                    pw_buys += 1
                    if bought_day is None:
                        bought_day = int(e[0] // DAY) - d0
                        bought_price = e[4] or 0.0
        act_days += len(days)
        obs_days = int((log.obs_end - d0 * DAY) // DAY)       # full days observed incl. install day
        if obs_days >= 2:
            n1 += 1; a1 += 1 in days
        if obs_days >= 8:
            n7 += 1; a7 += 7 in days
        if obs_days >= 7:
            nc += 1
            if bought_day is not None and bought_day < 7:
                c7 += 1
                rev7 += bought_price
    tot_views = sum(v for k, v in views.items() if k != "paywall") or 1
    return {
        "users": len(log.by_dev),
        "day1_retention": a1 / n1 if n1 else float("nan"),
        "day7_retention": a7 / n7 if n7 else float("nan"),
        "paid_by_day7": c7 / nc if nc else float("nan"),
        "revenue_per_100_installs": 100 * rev7 / nc if nc else float("nan"),
        "sessions_per_active_day": sess / act_days if act_days else float("nan"),
        "avg_session_seconds": float(np.mean(lens)) if lens else float("nan"),
        "paywall_conversion": pw_buys / pw_views if pw_views else float("nan"),
        "share_photo_logs": views.get("log_photo", 0) / tot_views,
        "share_manual_logs": views.get("log_manual", 0) / tot_views,
    }


METRIC_FMT = {"users": "{:.0f}", "revenue_per_100_installs": "${:.0f}", "sessions_per_active_day": "{:.2f}", "avg_session_seconds": "{:.0f}"}


def fmt_metric(k, v):
    if v != v:
        return "n/a"
    return METRIC_FMT.get(k, "{:.1%}").format(v)


def apply_overrides(rb: dict, overrides: dict) -> dict:
    """What-if edits like {'trial_days': 5, 'price': 6.99}. Dotted keys reach inside."""
    rb = copy.deepcopy(rb)
    for k, v in overrides.items():
        node = rb
        parts = k.split(".")
        for p in parts[:-1]:
            node = node[p]
        last = parts[-1]
        if isinstance(node.get(last), dict) and "value" in node[last]:
            node[last]["value"] = v
        else:
            node[last] = v
    return rb


def parse_overrides(items: list[str]) -> dict:
    out = {}
    for it in items or []:
        if "=" not in it:
            raise ConfigError(f"what-if '{it}' must look like key=value")
        k, v = it.split("=", 1)
        try:
            v = int(v) if v.isdigit() else float(v)
        except ValueError:
            pass
        out[k.strip()] = v
    return out


def new_users(n: int, days: int, seed: int, prices: list[float] | None = None, install_days: int | None = None):
    """A fresh population that installs over `install_days` and is watched until day `days`."""
    rng = np.random.default_rng((seed, 3))
    install_days = install_days or max(1, days // 2)
    out = []
    for i in range(n):
        t = rng.integers(0, install_days) * DAY + (6 + rng.random() * 16) * 3600
        out.append(dict(device_id=f"d{i:05d}", install_t=float(t), obs_end=float(days * DAY),
                        price=(prices[i % len(prices)] if prices else None)))
    return out


def load_schema(cfg_dir: Path):
    """The persona schema (needs the action catalog for its generated families)."""
    from humansim.catalog import Catalog, load_yaml
    from humansim.persona_schema import PersonaSchema
    sim = load_yaml(cfg_dir / "simulation.yaml")
    return PersonaSchema(cfg_dir / "persona_schema.yaml", Catalog(cfg_dir, sim))
