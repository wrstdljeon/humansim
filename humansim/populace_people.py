"""Use POPULACE people (data/populace/persons.parquet) as humansim personas.

Each simulated person starts as one POPULACE person: config/populace/persona_map.yaml pins the
humansim persona attributes that POPULACE knows (age, sex, education, income, family, job, sleep,
exercise, risk, privacy ...). Every other attribute is sampled from persona_schema.yaml consistent
with the pinned ones. The person's real-survey answers (gss_*, shed_*, nhanes_*) travel with them
(personas.jsonl, field "populace") so survey mode can use them.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import yaml

from .catalog import ConfigError

ANSWER_PREFIXES = ("gss_", "shed_", "nhanes_", "atus_", "ce_", "ced_", "twin_", "nfcs_")
KEEP_DEMOGRAPHICS = ["age", "age_band", "sex", "education", "income_band", "race_eth", "region", "state",
                     "marital", "employment", "occupation_group", "household_size", "children_in_household",
                     "born_in_us", "home", "has_smartphone"]


def _num(v):
    try:
        return float(str(v).split(".")[0] if str(v)[:1].isdigit() and ". " in str(v) else v)
    except (TypeError, ValueError):
        import re
        m = re.match(r"\s*(\d+(?:\.\d+)?)", str(v))
        return float(m.group(1)) if m else None


def _missing(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or str(v) in ("", "nan", "None")


def load_map(path: Path, schema) -> dict:
    M = yaml.safe_load(Path(path).read_text()) or {}
    for attr, r in M.items():
        if attr not in schema.attrs:
            raise ConfigError(f"{path}: '{attr}' is not a persona attribute")
        vals = set(map(str, schema.attrs[attr]["values"]))
        outs = []
        for v in (r.get("values") or {}).values():
            outs += v if isinstance(v, list) else [v]
        outs += r.get("labels") or []
        bad = [o for o in outs if str(o) not in vals]
        if bad:
            raise ConfigError(f"{path}: {attr} has values {bad} not in the persona schema {sorted(vals)}")
    return M


def pins(row: dict, M: dict) -> tuple[dict, dict]:
    fixed, allowed = {}, {}
    for attr, r in M.items():
        v = row.get(r["from"])
        if _missing(v):
            continue
        if r.get("copy"):
            out = str(v)
        elif r.get("number"):
            x = _num(v)
            if x is None:
                continue
            out = r["labels"][int(np.searchsorted(r["bins"], x, side="right"))]
        else:
            out = (r.get("values") or {}).get(str(v))
            if out is None:
                continue
        if isinstance(out, list):
            allowed[attr] = [str(o) for o in out]
        else:
            fixed[attr] = str(out)
    return fixed, allowed


def load_populace_personas(path: Path, map_path: Path, schema, rng, n: int) -> list[dict]:
    import pandas as pd
    if not Path(path).exists():
        raise ConfigError(f"{path} not found: run `python build_populace.py` first (persona_source: populace)")
    P = pd.read_parquet(path)
    M = load_map(map_path, schema)
    cols = [c for c in P.columns if c.startswith(ANSWER_PREFIXES)] + [c for c in KEEP_DEMOGRAPHICS if c in P]
    idx = rng.choice(len(P), size=n, replace=n > len(P))
    recs = []
    for k, i in enumerate(idx):
        row = P.iloc[int(i)].to_dict()
        fixed, allowed = pins(row, M)
        valid = {a: v for a, v in fixed.items() if v in schema.attrs[a]["values"]}
        r = schema.sample(rng, f"p{k:07d}", fixed=valid, allowed=allowed)
        r["source"] = "populace"
        r["populace_id"] = str(row.get("person_id"))
        r["populace"] = {c: (None if _missing(row[c]) else (row[c].item() if hasattr(row[c], "item") else row[c]))
                         for c in cols}
        recs.append(r)
    return recs
