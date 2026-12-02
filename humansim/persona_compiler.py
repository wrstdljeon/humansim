"""Persona compiler: persona (~550 schema attributes) -> humansim behavior profile.

One call per persona, cached. The LLM does NOT write 112 dwell times. It picks:
  - a base archetype (routine skeleton: work/commute/childcare structure)
  - a chronotype shift
  - which optional actions the person adopts, and which core actions they never do
  - per-category preference and dwell multipliers
  - a few per-action overrides (mean/sd minutes, preference) where the person
    clearly deviates (e.g. a heavy gamer)
Everything is validated and clamped before use.

Backends:
  mock       deterministic rules from core + freq_<action> attributes (free, offline, for testing
             and as a transparent baseline)
  anthropic  Claude via the Messages API (prompt-cached catalog, thread pool)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from .catalog import ConfigError

PROMPT_VERSION = "v1"
MINOR_AGES = {"Under 5", "5-12", "13-17"}
AGE_ORDER = ["Under 5", "5-12", "13-17", "18-24", "25-34", "35-44", "45-54",
             "55-64", "65-74", "75-84", "85+"]
EMPTY = {None, "", "None", "Unknown", "N/A", "null"}

# (legacy; unused) attribute keys
_LEGACY_KEYS = {
    "age_bracket", "region", "gender_identity", "urbanicity", "socioeconomic_band",
    "domain", "domain_characteristics", "seniority", "role_function", "company_size",
    "highest_education", "dominant_trait", "risk_tolerance", "values_priority",
    "health_energy_level", "health_sleep_quality", "health_caregiver_status",
    "health_mobility", "health_general_health", "health_fitness_level",
    "lifex_parenting_journey", "lifex_faith_journey", "lifex_relationship_history",
    "topic_fitness", "topic_sports",
}
BEHAVIOR_PREFIXES = ("lstyle_", "trait_", "val_", "sdt_")

# rough $ per 1M tokens (input, output), for the pre-run estimate only
PRICES = {"haiku": (1.0, 5.0), "sonnet": (3.0, 15.0), "opus": (5.0, 25.0)}


# --------------------------------------------------------------------- loading
NEUTRAL = {"Neutral", "Average", "Sometimes", "Moderate", "Medium", "Ambivert", "Intermediate",
           "Typical", "No preference"}
SESS_MULT = {"Much shorter": 0.5, "Shorter": 0.75, "Typical": 1.0, "Longer": 1.35, "Much longer": 1.8}
FREQ_PREF = {"Never": 0.0, "Rarely": 0.35, "Sometimes": 1.0, "Often": 1.8, "Daily": 3.0}
ESSENTIAL_CATS = {"sleep", "personal_care", "eating"}


def load_personas(cfg: dict, rng: np.random.Generator, n: int, root: Path, schema=None) -> list[dict]:
    """source: schema (sample from config/persona_schema.yaml) | folder (persona_*.yaml files)."""
    src = cfg.get("source", "schema")
    if src == "schema":
        if schema is None:
            raise ConfigError("persona source 'schema' needs config/persona_schema.yaml")
        return [schema.sample(rng, f"p{k:07d}") for k in range(n)]
    d = Path(os.path.expanduser(str(cfg.get("dataset_dir", ""))))
    if not d.is_absolute():
        d = root / d
    files = sorted(d.glob("persona_*.yaml"))
    if not files:
        raise ConfigError(f"no persona_*.yaml files in {d}")
    pool = []
    for f in files:
        rec = yaml.safe_load(f.read_text())
        if rec.get("dimensions", {}).get("age_bracket") in MINOR_AGES:
            continue                         # adults only
        rec["_path"] = str(f.resolve())
        pool.append(rec)
    idx = rng.choice(len(pool), size=n, replace=n > len(pool))
    return [pool[i] for i in idx]


def prompt_attributes(rec: dict, mode: str = "informative") -> dict:
    """informative = drop empty and middle-of-the-road values (saves ~half the tokens)."""
    out = {}
    for k, v in rec.get("dimensions", {}).items():
        if v in EMPTY:
            continue
        if mode == "informative" and v in NEUTRAL:
            continue
        out[k] = v
    return out


# --------------------------------------------------------------------- validation
def validate_profile(raw: dict, cat, archetypes: dict) -> dict:
    """Clamp and clean whatever the compiler returned."""
    clip = lambda x, lo, hi: float(min(max(float(x), lo), hi))
    arch = raw.get("archetype")
    if arch not in archetypes:
        arch = "office_worker" if "office_worker" in archetypes else next(iter(archetypes))
    ids, cats = set(cat.ids), set(cat.categories)
    prof = dict(
        archetype=arch,
        chronotype_shift_hours=clip(raw.get("chronotype_shift_hours", 0), -3, 4),
        exclude_actions=[a for a in raw.get("exclude_actions", []) or []
                         if a in ids and cat.actions[cat.idx[a]]["cat"] not in ESSENTIAL_CATS],
        adopt_optional=[a for a in raw.get("adopt_optional", []) or [] if a in ids],
        category_pref={c: clip(v, 0.1, 5) for c, v in (raw.get("category_pref") or {}).items() if c in cats},
        category_dwell_mult={c: clip(v, 0.25, 4) for c, v in (raw.get("category_dwell_mult") or {}).items() if c in cats},
        action_overrides={},
        rationale=str(raw.get("rationale", ""))[:400],
    )
    for aid, o in (raw.get("action_overrides") or {}).items():
        if aid not in ids or not isinstance(o, dict):
            continue
        i = cat.idx[aid]
        bm = cat.mean[i]
        clean = {}
        if "mean" in o:
            clean["mean"] = clip(o["mean"], max(0.5, bm / 4), bm * 4)
        if "sd" in o:
            clean["sd"] = clip(o["sd"], 0.2, clean.get("mean", bm) * 2)
        if "pref" in o:
            clean["pref"] = clip(o["pref"], 0.05, 6)
        if clean:
            prof["action_overrides"][aid] = clean
    return prof


# --------------------------------------------------------------------- mock backend
def mock_profile(attrs: dict, cat, archetypes: dict) -> dict:
    """Transparent rules: core attributes pick the routine; freq_<action> sets adoption
    and preference directly. Free, deterministic, good baseline to compare an LLM against."""
    g = lambda k, d=None: attrs.get(k, d)
    age, emp = g("age_bracket", "35-44"), g("employment", "Full-time")
    kids = g("children_at_home", "None")
    if emp == "Retired" or age == "75+":
        arch = "retiree"
    elif emp == "Student":
        arch = "college_student"
    elif g("work_schedule") in ("Shift work", "On-call") and emp in ("Full-time", "Part-time"):
        arch = "shift_worker"
    elif emp == "Self-employed":
        arch = "freelancer_creator"
    elif kids not in ("None", None) and emp in ("Full-time", "Part-time", "Homemaker"):
        arch = "parent_young_kids"
    elif g("work_location") == "Remote" or emp in ("Unemployed", "Homemaker"):
        arch = "remote_worker"
    else:
        arch = "office_worker"
    arch = arch if arch in archetypes else next(iter(archetypes))

    shift = {"Early bird": -1.2, "Night owl": 1.8}.get(g("chronotype"), 0.0)
    shift += {"Sleep in": 0.3}.get(g("weekend_rhythm"), 0.0)

    excl, adopt, ov = [], [], {}
    for aid in cat.ids:
        f = g(f"freq_{aid}")
        if f is None:
            continue
        a = cat.actions[cat.idx[aid]]
        if f == "Never":
            if a["cat"] in ESSENTIAL_CATS:
                f = "Rarely"
            elif not a["optional"]:
                excl.append(aid)
                continue
            else:
                continue
        if a["optional"]:
            adopt.append(aid)
        o = {}
        if FREQ_PREF[f] != 1.0:
            o["pref"] = FREQ_PREF[f]
        sm = SESS_MULT.get(g(f"sesslen_{aid}"), 1.0)
        if sm != 1.0:
            o["mean"], o["sd"] = a["mean"] * sm, a["sd"] * sm
        if o:
            ov[aid] = o

    cp, dm = {}, {}
    cp["phone_apps"] = {"<2h": 0.5, "2-4h": 0.9, "4-6h": 1.4, "6h+": 2.0}.get(g("daily_screen_time"), 1.0)
    cp["social"] = {"Strong introvert": 0.5, "Introvert": 0.75, "Extrovert": 1.35, "Strong extrovert": 1.7}.get(g("social_battery"), 1.0)
    cp["exercise"] = {"Never": 0.2, "Rarely": 0.5, "Several times a week": 1.6, "Daily": 2.2}.get(g("exercise_frequency"), 1.0)
    if g("energy_level") in ("Low", "Very low"):
        cp["idle"] = 1.6
        cp["exercise"] *= 0.6
    dm["media_screen"] = {"None": 0.5, "Light": 0.75, "Heavy": 1.4}.get(g("tv_habit"), 1.0)
    dm["hobbies"] = {"Dedicated": 1.3, "Obsessive": 1.7, "Dabbler": 0.7}.get(g("hobby_intensity"), 1.0)
    if g("mobility") == "Very limited":
        cp["exercise"] *= 0.3
        dm["commute"] = 1.5
    if g("patience_with_tech") == "Very low":
        dm["phone_apps"] = 0.7
    why = f"{age}, {emp}, kids={kids}, {g('work_location')} -> {arch}; chronotype {g('chronotype')}"
    return dict(archetype=arch, chronotype_shift_hours=shift, exclude_actions=excl,
                adopt_optional=adopt, category_pref=cp, category_dwell_mult=dm,
                action_overrides=ov, rationale=why)


# --------------------------------------------------------------------- LLM backend
def catalog_prompt(cat, archetypes: dict) -> str:
    lines = ["ARCHETYPES (routine skeletons; pick exactly one):"]
    for name, a in archetypes.items():
        ex = ", ".join(a.get("exclude_categories") or []) or "none"
        lines.append(f"- {name}: never does categories [{ex}]; hour_shift {a.get('hour_shift', 0)}")
    lines.append("\nCATEGORIES: " + ", ".join(cat.categories))
    lines.append("\nACTIONS (id | category | baseline mean/sd minutes | optional?):")
    for a in cat.actions:
        if a["id"] in cat.trend_actions:
            continue
        lines.append(f"{a['id']} | {a['cat']} | {a['mean']:g}/{a['sd']:g} | {'opt' if a['optional'] else 'core'}")
    return "\n".join(lines)


SYSTEM = """You convert a persona profile into daily-behavior parameters for a time-use simulator.
Attributes named freq_<action_id> state how often the person does that action, and
sesslen_<action_id> how long a session lasts vs most people; honor both.
Middle-of-the-road attributes were omitted to save space.
The simulator already has population baselines. Only describe how THIS person deviates.
Be realistic and grounded: infer from the attributes, do not invent extreme behavior.

Return ONLY a JSON object with these keys:
{"archetype": <one archetype name>,
 "chronotype_shift_hours": <number, -3..4; + = later sleep/wake>,
 "exclude_actions": [<core action ids this person never does>],
 "adopt_optional": [<optional action ids this person does at all>],
 "category_pref": {<category>: <multiplier 0.1..5, how often vs baseline>},
 "category_dwell_mult": {<category>: <multiplier 0.25..4, how long per session>},
 "action_overrides": {<action id>: {"mean": <min>, "sd": <min>, "pref": <0.05..6>}},
 "rationale": "<one sentence>"}
Put dwell (mean/sd minutes) in action_overrides wherever sesslen_ or other attributes imply a
clear deviation from the baseline; use category_dwell_mult for broad patterns.

"""


def _json_from_text(t: str) -> dict:
    m = re.search(r"\{.*\}", t, re.S)
    if not m:
        raise ValueError("no JSON object in model output")
    return json.loads(m.group(0))


class Compiler:
    def __init__(self, cfg: dict, cat, archetypes: dict, root: Path):
        self.cfg, self.cat, self.arch = cfg, cat, archetypes
        self.backend = cfg.get("compiler", "mock")
        self.model = cfg.get("model", "claude-haiku-4-5")
        self.attr_mode = cfg.get("attributes", "informative")
        cache = Path(cfg.get("cache", "cache/persona_profiles.json"))
        self.cache_path = cache if cache.is_absolute() else root / cache
        self.cache = json.loads(self.cache_path.read_text()) if self.cache_path.exists() else {}
        self.catalog_text = catalog_prompt(cat, archetypes)
        cat_sig = hashlib.sha1(self.catalog_text.encode()).hexdigest()[:10]
        self.sig = f"{PROMPT_VERSION}:{self.backend}:{self.model if self.backend != 'mock' else '-'}:{cat_sig}"
        self.stats = dict(cached=0, compiled=0, failed=0, in_tok=0, out_tok=0)

    def key(self, rec: dict) -> str:
        attrs = prompt_attributes(rec, self.attr_mode)
        h = hashlib.sha1(json.dumps(attrs, sort_keys=True).encode()).hexdigest()[:16]
        return f"{self.sig}:{rec.get('persona_id')}:{h}"

    def estimate(self, recs: list[dict]) -> tuple[int, float]:
        todo = {self.key(r): r for r in recs if self.key(r) not in self.cache}
        if self.backend == "mock" or not todo:
            return len(todo), 0.0
        tier = next((k for k in PRICES if k in self.model), "sonnet")
        pin, pout = PRICES[tier]
        cat_tok = len(self.catalog_text) / 4
        per_in = np.mean([len(json.dumps(prompt_attributes(r, self.attr_mode))) / 4 for r in todo.values()])
        # catalog is prompt-cached after the first call (~10% price on reads)
        usd = len(todo) * (per_in * pin + 0.1 * cat_tok * pin + 1200 * pout) / 1e6 + cat_tok * pin * 1.25 / 1e6
        return len(todo), float(usd)

    def compile_all(self, recs: list[dict]) -> dict[str, dict]:
        todo = {}
        for r in recs:
            k = self.key(r)
            if k in self.cache:
                self.stats["cached"] += 1
            else:
                todo[k] = r
        if todo:
            if self.backend == "mock":
                for k, r in todo.items():
                    self.cache[k] = mock_profile(r.get("dimensions", {}), self.cat, self.arch)
                    self.stats["compiled"] += 1
            elif self.backend == "anthropic":
                self._compile_llm(todo)
            else:
                raise ConfigError(f"unknown persona compiler '{self.backend}'")
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self.cache))
        return {self.key(r): validate_profile(self.cache.get(self.key(r)) or {}, self.cat, self.arch)
                for r in recs}

    def _compile_llm(self, todo: dict):
        try:
            import anthropic
        except ImportError:
            raise ConfigError("pip install anthropic (needed for compiler: anthropic)")
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise ConfigError("ANTHROPIC_API_KEY not set (needed for compiler: anthropic)")
        client = anthropic.Anthropic()
        system = [{"type": "text", "text": SYSTEM + self.catalog_text,
                   "cache_control": {"type": "ephemeral"}}]

        def one(item):
            k, r = item
            user = ("PERSONA ATTRIBUTES:\n" +
                    "\n".join(f"{a}: {v}" for a, v in prompt_attributes(r, self.attr_mode).items()))
            for attempt in range(3):
                try:
                    msg = client.messages.create(model=self.model, max_tokens=int(self.cfg.get("max_output_tokens", 2500)), system=system,
                                                 messages=[{"role": "user", "content": user}])
                    out = _json_from_text("".join(b.text for b in msg.content if getattr(b, "type", "") == "text"))
                    return k, out, msg.usage.input_tokens + (getattr(msg.usage, "cache_read_input_tokens", 0) or 0), msg.usage.output_tokens
                except Exception as e:                       # retry, then give up
                    err = e
                    time.sleep(2 ** attempt)
            return k, None, 0, 0

        with ThreadPoolExecutor(max_workers=int(self.cfg.get("max_workers", 8))) as ex:
            for n, (k, out, ti, to) in enumerate(ex.map(one, todo.items()), 1):
                if out is None:
                    self.stats["failed"] += 1
                    continue
                self.cache[k] = out
                self.stats["compiled"] += 1
                self.stats["in_tok"] += ti
                self.stats["out_tok"] += to
                if n % 50 == 0:
                    print(f"  compiled {n}/{len(todo)}")
                    self.cache_path.write_text(json.dumps(self.cache))
