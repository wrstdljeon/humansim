"""Build a synthetic population from free public surveys by statistical matching.

1. Backbone: adults from the Census ACS person file, sampled in proportion to their
   weights, joined to their household record. Every backbone fact is real.
2. GSS core: one donor per person (matched on demographics) gives the core opinions.
3. GSS split-ballot items: each matched on demographics + anchors from the core answers.
4. SHED: one donor per person, matched on demographics + bridge answers from GSS.
5. NHANES: one donor per person, matched on demographics + the health bridge.

Matching ("hot deck"): try every key; if fewer than `min_donors` respondents share them,
drop the least important key and try again. Pick a donor in proportion to its survey weight.
"""
from __future__ import annotations

import io
import math
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .catalog import ConfigError, load_yaml

AGE_EDGES = [18, 25, 35, 45, 55, 65, 75, 200]
AGE_LABELS = ["18-24", "25-34", "35-44", "45-54", "55-64", "65-74", "75+"]
INC_EDGES = [-1e12, 25_000, 50_000, 75_000, 100_000, 150_000, 1e12]
INC_LABELS = ["<$25k", "$25-50k", "$50-75k", "$75-100k", "$100-150k", "$150k+"]
POV_EDGES = [-1, 100, 200, 400, 1e9]
POV_LABELS = ["Below poverty", "1-2x poverty", "2-4x poverty", "4x+ poverty"]
EDU5 = ["Less than high school", "High school", "Some college/associate", "Bachelor's", "Graduate degree"]
REGION = {1: "Northeast", 2: "Midwest", 3: "South", 4: "West"}
STATES = {1: "AL", 2: "AK", 4: "AZ", 5: "AR", 6: "CA", 8: "CO", 9: "CT", 10: "DE", 11: "DC", 12: "FL", 13: "GA",
          15: "HI", 16: "ID", 17: "IL", 18: "IN", 19: "IA", 20: "KS", 21: "KY", 22: "LA", 23: "ME", 24: "MD",
          25: "MA", 26: "MI", 27: "MN", 28: "MS", 29: "MO", 30: "MT", 31: "NE", 32: "NV", 33: "NH", 34: "NJ",
          35: "NM", 36: "NY", 37: "NC", 38: "ND", 39: "OH", 40: "OK", 41: "OR", 42: "PA", 44: "RI", 45: "SC",
          46: "SD", 47: "TN", 48: "TX", 49: "UT", 50: "VT", 51: "VA", 53: "WA", 54: "WV", 55: "WI", 56: "WY",
          72: "PR"}
OCC = [(10, 440, "Management"), (500, 960, "Business and financial"), (1005, 1240, "Computer and math"),
       (1305, 1560, "Architecture and engineering"), (1600, 1980, "Science"), (2001, 2060, "Community and social service"),
       (2100, 2180, "Legal"), (2205, 2555, "Education"), (2600, 2920, "Arts, media and sports"),
       (3000, 3550, "Healthcare practitioners"), (3601, 3655, "Healthcare support"), (3700, 3960, "Protective service"),
       (4000, 4160, "Food preparation and serving"), (4200, 4255, "Building and grounds maintenance"),
       (4330, 4655, "Personal care and service"), (4700, 4965, "Sales"), (5000, 5940, "Office and administrative"),
       (6005, 6130, "Farming, fishing and forestry"), (6200, 6950, "Construction and extraction"),
       (7000, 7640, "Installation and repair"), (7700, 8990, "Production"), (9005, 9760, "Transportation"),
       (9800, 9830, "Military")]
JWTRNS = {1: "Car, truck or van", 2: "Bus", 3: "Subway or elevated rail", 4: "Long-distance train or commuter rail",
          5: "Light rail or streetcar", 6: "Ferryboat", 7: "Taxicab", 8: "Motorcycle", 9: "Bicycle", 10: "Walked",
          11: "Worked from home", 12: "Other"}


def band(x, edges, labels):
    return pd.cut(pd.to_numeric(x, errors="coerce"), bins=edges, labels=labels, right=False).astype("object")


def occ_group(code):
    if pd.isna(code):
        return None
    c = int(code)
    for lo, hi, name in OCC:
        if lo <= c <= hi:
            return name
    return None


# ------------------------------------------------------------------ bridges
def tertile(values: pd.Series, order: list, w: np.ndarray, rng) -> pd.Series:
    """Relative position on an ordered answer scale, as Low / Mid / High thirds of the
    (weighted) survey population. Different surveys use different scales for the same idea
    (4-point vs 5-point health); thirds of each survey's own population line them up
    without forcing one survey's answer mix onto another. Ties are split at random."""
    rank = values.map({v: i for i, v in enumerate(order)})
    ok = rank.notna().to_numpy()
    out = pd.Series([None] * len(values), index=values.index, dtype=object)
    if not ok.any():
        return out
    r = rank[ok].to_numpy(int)
    ww = w[ok]
    share = np.bincount(r, weights=ww, minlength=len(order)) / ww.sum()
    before = np.concatenate([[0], np.cumsum(share)[:-1]])
    u = before[r] + rng.random(len(r)) * share[r]
    out[ok] = np.array(["Low", "Mid", "High"])[np.minimum((u * 3).astype(int), 2)]
    return out


def coarse(values: pd.Series, n: int = 3) -> pd.Series:
    """Collapse an answer to at most n groups (most common answers kept, rest -> 'other')
    so it can serve as a matching key without splitting donors too thin."""
    top = values.value_counts().index[: n - 1].tolist()
    return values.where(values.isna() | values.isin(top), "other")


# ------------------------------------------------------------------ hot deck
def hotdeck(recip: pd.DataFrame, donors: pd.DataFrame, keys: list[str], weight: str, rng,
            min_donors: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """For each recipient row, the position (into donors) of a matched donor, and how many
    keys matched (len(keys) = all, 0 = drawn from everyone)."""
    n = len(recip)
    out = np.full(n, -1, dtype=np.int64)
    level = np.zeros(n, dtype=np.int16)
    w_all = donors[weight].to_numpy(dtype=float)
    for L in range(len(keys), 0, -1):
        todo = np.where(out < 0)[0]
        if len(todo) == 0:
            break
        ks = keys[:L]
        ok = donors[ks].notna().all(axis=1).to_numpy()
        pool = donors.loc[ok, ks].copy()
        pool["_pos"] = np.where(ok)[0]
        cells = {}
        for key, g in pool.groupby(ks, sort=False, dropna=True):
            if len(g) >= (min_donors if L > 1 else 1):
                pos = g["_pos"].to_numpy()
                cw = np.cumsum(w_all[pos])
                cells[key if isinstance(key, tuple) else (key,)] = (pos, cw)
        sub = recip.iloc[todo][ks]
        valid = sub.notna().all(axis=1).to_numpy()
        tup = list(map(tuple, sub.to_numpy(dtype=object)))
        groups = {}
        for i, t in zip(todo[valid], [t for t, v in zip(tup, valid) if v]):
            groups.setdefault(t, []).append(i)
        for t, idx in groups.items():
            c = cells.get(t)
            if c is None:
                continue
            pos, cw = c
            draw = np.searchsorted(cw, rng.random(len(idx)) * cw[-1], side="right")
            out[idx] = pos[np.minimum(draw, len(pos) - 1)]
            level[idx] = L
    todo = np.where(out < 0)[0]
    if len(todo):                                    # nothing matched: anyone, by weight
        cw = np.cumsum(w_all)
        out[todo] = np.minimum(np.searchsorted(cw, rng.random(len(todo)) * cw[-1], side="right"), len(donors) - 1)
    return out, level


# ------------------------------------------------------------------ readers
def read_acs(raw: Path, n: int, rng, log=print) -> pd.DataFrame:
    pcols = ["SERIALNO", "PWGTP", "AGEP", "SEX", "SCHL", "ESR", "WKHP", "MAR", "REGION", "STATE", "ADJINC", "OCCP",
             "JWMNP", "JWTRNS", "POVPIP", "HISP", "RAC1P", "NATIVITY", "PINCP", "LANX", "LANP", "MIG"]
    parts = []
    with zipfile.ZipFile(raw / "csv_pus.zip") as z:
        for name in sorted(x for x in z.namelist() if x.endswith(".csv")):
            log(f"  reading {name}")
            for chunk in pd.read_csv(z.open(name), usecols=pcols, dtype={"SERIALNO": str}, chunksize=500_000):
                parts.append(chunk[chunk.AGEP >= 18])
    P = pd.concat(parts, ignore_index=True)
    log(f"  {len(P):,} adult person records")
    hcols = ["SERIALNO", "HINCP", "NP", "HUPAC", "TEN", "VEH", "ACCESSINET", "SMARTPHONE", "LAPTOP", "FS"]
    hp = []
    with zipfile.ZipFile(raw / "csv_hus.zip") as z:
        for name in sorted(x for x in z.namelist() if x.endswith(".csv")):
            for chunk in pd.read_csv(z.open(name), usecols=hcols, dtype={"SERIALNO": str}, chunksize=500_000):
                hp.append(chunk)
    H = pd.concat(hp, ignore_index=True)
    w = P.PWGTP.to_numpy(float)
    pick = rng.choice(len(P), size=n, replace=True, p=w / w.sum())
    S = P.iloc[pick].reset_index(drop=True).merge(H, on="SERIALNO", how="left")
    d = pd.DataFrame({"person_id": [f"pp{i:06d}" for i in range(n)]})
    d["age"] = S.AGEP.astype(int)
    d["age_band"] = band(S.AGEP, AGE_EDGES, AGE_LABELS)
    d["sex"] = S.SEX.map({1: "Male", 2: "Female"})
    schl = S.SCHL
    d["education"] = np.select([schl <= 15, schl <= 17, schl <= 20, schl == 21, schl >= 22], EDU5, None)
    inc = S.HINCP * S.ADJINC / 1e6
    d["household_income"] = inc.round(-2)
    d["income_band"] = band(inc, INC_EDGES, INC_LABELS)
    d["pov_band"] = band(S.POVPIP, POV_EDGES, POV_LABELS)
    hisp = S.HISP > 1
    d["race_eth"] = np.select([hisp, S.RAC1P == 1, S.RAC1P == 2, S.RAC1P == 6],
                              ["Hispanic", "White (non-Hispanic)", "Black (non-Hispanic)", "Asian (non-Hispanic)"],
                              "Other/multiple (non-Hispanic)")
    d["region"] = S.REGION.map(REGION)
    d["state"] = S.STATE.map(STATES)
    d["marital"] = S.MAR.map({1: "Married", 2: "Previously married", 3: "Previously married",
                              4: "Previously married", 5: "Never married"})
    working = S.ESR.isin([1, 2, 4, 5])
    d["employment"] = np.select([working & (S.WKHP >= 35), working], ["Working full-time", "Working part-time"],
                                "Not working")
    d["work_hours_week"] = S.WKHP
    d["occupation_group"] = [occ_group(x) if w_ else None for x, w_ in zip(S.OCCP, working)]
    d["commute_minutes"] = S.JWMNP
    d["commute_mode"] = S.JWTRNS.map(JWTRNS)
    d["born_in_us"] = S.NATIVITY.map({1: "Yes", 2: "No"})
    # language spoken at home (LANP 1200 = Spanish) and whether they moved in the past year (MIG)
    d["home_language"] = np.select([S.LANX == 2, S.LANP == 1200, S.LANX == 1], ["English only", "Spanish", "Other"], None)
    d["moved_past_year"] = S.MIG.map({1: "No", 2: "Yes (from abroad)", 3: "Yes"})
    d["household_size"] = S.NP
    d["children_in_household"] = S.HUPAC.map({1: "Yes", 2: "Yes", 3: "Yes", 4: "No"})
    d["home"] = S.TEN.map({1: "Own (mortgage)", 2: "Own (free and clear)", 3: "Rent", 4: "Occupied without rent"})
    d["vehicles"] = S.VEH.map({0: "0", 1: "1", 2: "2", 3: "3+", 4: "3+", 5: "3+", 6: "3+"})
    d["home_internet"] = S.ACCESSINET.map({1: "Yes, paid", 2: "Yes, free", 3: "No"})
    d["has_smartphone"] = S.SMARTPHONE.map({1: "Yes", 2: "No"})
    d["has_laptop"] = S.LAPTOP.map({1: "Yes", 2: "No"})
    d["snap_benefits"] = S.FS.map({1: "Yes", 2: "No"})
    return d


def _fix_text(v):
    """Undo UTF-8 read as Latin-1 (e.g. 'donâ\x80\x99t' -> 'don't')."""
    if isinstance(v, str) and "â" in v:
        try:
            v = v.encode("latin-1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    return v.replace("\u2019", "'") if isinstance(v, str) else v


def stata_labels(series, labels: dict):
    lab = {k: _fix_text(v) for k, v in (labels or {}).items() if isinstance(k, (int, float))}
    s = pd.to_numeric(series, errors="coerce")
    s = s.where(s >= 0)
    return s.map(lambda v: lab.get(int(v), str(int(v)) if float(v).is_integer() else v) if pd.notna(v) else None)


def read_gss(raw: Path, cfg: dict, rng, log=print) -> tuple[pd.DataFrame, dict, dict]:
    import pyreadstat
    path = next((raw / "gss").rglob("*.dta"), None)
    if path is None:
        with zipfile.ZipFile(raw / "GSS_stata.zip") as z:
            z.extractall(raw / "gss")
        path = next((raw / "gss").rglob("*.dta"))
    base = ["year", cfg["weight"], "age", "sex", "degree", "educ", "income16", "region", "marital", "wrkstat", "race",
            "hispanic"]
    want = base + cfg["core"] + cfg["items"]
    _, meta = pyreadstat.read_dta(str(path), metadataonly=True, encoding="latin1")
    have = [c for c in dict.fromkeys(want) if c in meta.column_names]
    missing = sorted(set(want) - set(have))
    if missing:
        log(f"  GSS: not in file, skipped: {missing}")
    df, meta = pyreadstat.read_dta(str(path), usecols=have, apply_value_formats=False, encoding="latin1")
    df = df[df.year.isin(cfg["years"]) & df[cfg["weight"]].notna()].reset_index(drop=True)
    V = meta.variable_value_labels
    g = pd.DataFrame({"_w": df[cfg["weight"]].astype(float)})
    g["age_band"] = band(df.age, AGE_EDGES, AGE_LABELS)
    g["sex"] = df.sex.map({1: "Male", 2: "Female"})
    g["education"] = df.degree.map({0: EDU5[0], 1: EDU5[1], 2: EDU5[2], 3: EDU5[3], 4: EDU5[4]})
    # GSS's degree puts "some college, no degree" under high school; the Census (and the other surveys)
    # call it some college. Years of school (educ 13+) tell them apart.
    if "educ" in df:
        g.loc[(df.degree == 1) & (df.educ >= 13), "education"] = EDU5[2]
    inc = df.income16
    g["income_band"] = np.select([inc <= 14, inc <= 18, inc <= 20, inc <= 22, inc <= 24, inc <= 26],
                                 INC_LABELS, None)
    g.loc[inc.isna(), "income_band"] = None
    g["race_eth"] = np.select([df.hispanic > 1, df.race == 1, df.race == 2], ["Hispanic", "White (non-Hispanic)",
                              "Black (non-Hispanic)"], "Other/multiple (non-Hispanic)")
    g["region"] = df.region.map(REGION)
    g["marital"] = df.marital.map({1: "Married", 2: "Previously married", 3: "Previously married",
                                   4: "Previously married", 5: "Never married"})
    g["employment"] = df.wrkstat.map({1: "Working full-time", 2: "Working part-time", 3: "Working full-time"}).fillna(
        df.wrkstat.where(df.wrkstat.isna(), "Not working"))
    traits = {}
    for c in cfg["core"] + cfg["items"]:
        if c in df:
            g[c] = stata_labels(df[c], V.get(c))
            traits[c] = meta.column_names_to_labels.get(c) or c
    pv, at, pid = df.polviews, df.attend, df.partyid
    g["polview3"] = np.select([pv <= 3, pv == 4, pv >= 5], ["Liberal", "Moderate", "Conservative"], None)
    g.loc[pv.isna(), "polview3"] = None
    g["attend3"] = np.select([at <= 2, at <= 5, at >= 6], ["Rarely/never", "Sometimes", "Often"], None)
    g.loc[at.isna(), "attend3"] = None
    g["partyid3"] = np.select([pid <= 2, pid == 3, pid <= 6, pid == 7], ["Democrat-leaning", "Independent",
                              "Republican-leaning", "Other party"], None)
    g.loc[pid.isna(), "partyid3"] = None
    w = g["_w"].to_numpy()
    g["fin3"] = tertile(df.satfin, [3, 2, 1], w, rng)          # not satisfied .. pretty well satisfied
    g["health3"] = tertile(df.health, [4, 3, 2, 1], w, rng)    # poor .. excellent
    for c in cfg["core"]:
        if c in g:
            g["a_" + c] = coarse(g[c], 3)                      # candidate anchors for split-ballot items
    return g, traits, V


def read_shed(raw: Path, cfg: dict, rng) -> tuple[pd.DataFrame, dict]:
    import pyreadstat
    path = next((raw / "shed").rglob("*.dta"), None)
    if path is None:
        with zipfile.ZipFile(raw / "shed2025.zip") as z:
            z.extractall(raw / "shed")
        path = next((raw / "shed").rglob("*.dta"))
    df, meta = pyreadstat.read_dta(str(path), apply_value_formats=False, encoding="latin1")
    V = meta.variable_value_labels
    s = pd.DataFrame({"_w": df[cfg["weight"]].astype(float)})
    s["age_band"] = df.ppagecat.map(dict(enumerate(AGE_LABELS, 1)))
    s["sex"] = df.ppgender.map({1: "Male", 2: "Female"})
    s["education"] = df.ppeduc5.map(dict(enumerate(EDU5, 1)))
    s["income_band"] = df.ppinc7.map({1: INC_LABELS[0], 2: INC_LABELS[0], 3: INC_LABELS[1], 4: INC_LABELS[2],
                                      5: INC_LABELS[3], 6: INC_LABELS[4], 7: INC_LABELS[5]})
    s["race_eth"] = df.ppethm.map({1: "White (non-Hispanic)", 2: "Black (non-Hispanic)",
                                   3: "Other/multiple (non-Hispanic)", 4: "Hispanic", 5: "Other/multiple (non-Hispanic)"})
    s["region"] = df.ppreg4.map(REGION)
    s["marital"] = df.ppmarit5.map({1: "Married", 2: "Previously married", 3: "Previously married",
                                    4: "Previously married", 5: "Never married"})
    s["employment"] = df.ppemploy.map({1: "Working full-time", 2: "Working part-time", 3: "Not working"})
    w = s["_w"].to_numpy()
    s["fin3"] = tertile(df.B2, [1, 2, 3, 4], w, rng)              # difficult .. living comfortably
    s["health3"] = tertile(df.pph10001, [5, 4, 3, 2, 1], w, rng)  # poor .. excellent
    traits = {}
    for c, q in cfg["items"].items():
        if c in df:
            s[c] = stata_labels(df[c], V.get(c))
            traits[c] = q
    return s, traits


def read_nhanes(raw: Path, cfg: dict, rng) -> tuple[pd.DataFrame, dict]:
    rd = lambda f: pd.read_sas(raw / f, format="xport")
    D = rd("DEMO_L.xpt")
    for f in ["DR1TOT_L.xpt", "PAQ_L.xpt", "BMX_L.xpt", "SLQ_L.xpt", "HUQ_L.xpt"]:
        D = D.merge(rd(f), on="SEQN", how="left", suffixes=("", "_x"))
    D = D[(D.RIDAGEYR >= 18) & (D.WTMEC2YR > 0)].reset_index(drop=True)
    h = pd.DataFrame({"_w": D.WTMEC2YR.astype(float)})
    h["age_band"] = band(D.RIDAGEYR, AGE_EDGES, AGE_LABELS)
    h["sex"] = D.RIAGENDR.map({1: "Male", 2: "Female"})
    h["education"] = D.DMDEDUC2.map({1: EDU5[0], 2: EDU5[0], 3: EDU5[1], 4: EDU5[2], 5: "Bachelor's+"})
    h["pov_band"] = band(D.INDFMPIR * 100, POV_EDGES, POV_LABELS)
    h["race_eth"] = D.RIDRETH3.map({1: "Hispanic", 2: "Hispanic", 3: "White (non-Hispanic)", 4: "Black (non-Hispanic)",
                                    6: "Asian (non-Hispanic)", 7: "Other/multiple (non-Hispanic)"})
    h["marital"] = D.DMDMARTZ.map({1: "Married", 2: "Previously married", 3: "Never married"})
    h["health3"] = tertile(D.HUQ010, [5, 4, 3, 2, 1], h["_w"].to_numpy(), rng)
    h["health_selfrated"] = D.HUQ010.map({1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"})
    h["kcal_day"] = band(D.DR1TKCAL, [0, 1500, 2000, 2500, 3000, 1e9],
                         ["<1,500", "1,500-2,000", "2,000-2,500", "2,500-3,000", "3,000+"])
    h["bmi_cat"] = band(D.BMXBMI, [0, 18.5, 25, 30, 1e9], ["Underweight", "Normal", "Overweight", "Obese"])
    h["sleep_weekday"] = band(D.SLD012, [0, 6, 7, 8, 9, 30], ["<6 h", "6-7 h", "7-8 h", "8-9 h", "9+ h"])
    sed = D.PAD680.where(D.PAD680 < 7000)
    h["sedentary_day"] = band(sed, [0, 240, 480, 720, 1e9], ["<4 h", "4-8 h", "8-12 h", "12+ h"])
    per_week = {"D": 7, "W": 1, "M": 12 / 52, "Y": 1 / 52}

    def weekly(q, u, mins):
        unit = u.map(lambda x: x.decode() if isinstance(x, bytes) else x)
        f = q.where(q < 7000) * unit.map(per_week)
        m = mins.where(mins < 7000)
        return (f * m).fillna(0).where(~(q.isna() & u.isna()), 0)

    mvpa = weekly(D.PAD790Q, D.PAD790U, D.PAD800) + 2 * weekly(D.PAD810Q, D.PAD810U, D.PAD820)
    mvpa = mvpa.where(D.PAD790Q.notna() | D.PAD810Q.notna() | D.PAD680.notna())
    h["active_level"] = band(mvpa, [-1, 1, 150, 1e9], ["Inactive", "Some activity (<150 min/wk)", "Active (150+ min/wk)"])
    traits = dict(cfg["items"])
    return h, traits


# ------------------------------------------------------------------ the build
# ------------------------------------------------------------------ BLS: time use (ATUS)
# minutes per day; groups of 6-digit ATUS activity codes (column t + code)
ATUS_GROUPS = {
    "sleep": ["t0101"],
    "work": ["t05"],
    "tv": ["t120303", "t120304"],
    "games_computer": ["t120307", "t120308"],
    "socializing": ["t1201", "t1202"],
    "exercise": ["t13"],
    "chores": ["t02"],
    "childcare": ["t0301", "t0302", "t0303"],
    "shopping": ["t0701"],
    "eating": ["t11"],
    "travel": ["t18"],
}
ATUS_BANDS = {
    "sleep": ([0, 420, 480, 540, 600, 1e9], ["<7 h", "7-8 h", "8-9 h", "9-10 h", "10+ h"]),
    "work": ([0, 1, 120, 300, 1e9], ["None", "<2 h", "2-5 h", "5+ h"]),
    "screen": ([0, 60, 120, 180, 300, 1e9], ["<1 h", "1-2 h", "2-3 h", "3-5 h", "5+ h"]),
    "socializing": ([0, 15, 45, 90, 1e9], ["<15 min", "15-45 min", "45-90 min", "90+ min"]),
    "exercise": ([0, 1, 15, 45, 1e9], ["None", "<15 min", "15-45 min", "45+ min"]),
    "chores": ([0, 30, 90, 180, 1e9], ["<30 min", "30-90 min", "1.5-3 h", "3+ h"]),
    "childcare": ([0, 1, 30, 90, 1e9], ["None", "<30 min", "30-90 min", "90+ min"]),
    "shopping": ([0, 1, 20, 45, 1e9], ["None", "<20 min", "20-45 min", "45+ min"]),
    "travel": ([0, 30, 60, 120, 1e9], ["<30 min", "30-60 min", "1-2 h", "2+ h"]),
}


def atus_keys(age, sex, educ, labor, ftpt, spouse, kids):
    d = pd.DataFrame(index=age.index)
    d["age_band"] = band(age, AGE_EDGES, AGE_LABELS)
    d["sex"] = sex.map({1: "Male", 2: "Female"})
    d["education"] = np.select([educ <= 38, educ == 39, educ <= 42, educ == 43, educ >= 44],
                               ["Less than high school", "High school", "Some college/associate", "Bachelor's",
                                "Graduate degree"], None)
    d["employment"] = np.select([labor.isin([1, 2]) & (ftpt == 1), labor.isin([1, 2])],
                                ["Working full-time", "Working part-time"], "Not working")
    d["married"] = np.where(spouse == 1, "Married", "Not married")
    d["kids"] = np.where(kids > 0, "Yes", "No")
    return d


def read_atus(raw: Path, cfg: dict) -> pd.DataFrame:
    with zipfile.ZipFile(raw / "atussum-0324.zip") as z:
        name = next(n for n in z.namelist() if n.endswith(".dat"))
        head = pd.read_csv(z.open(name), nrows=0).columns
        tcols = [c for c in head if c.startswith("t") and c[1:].isdigit()]
        use = ["TUCASEID", "TUYEAR", "TUFNWGTP", "TU20FWGT", "TEAGE", "TESEX", "PEEDUCA", "TELFS", "TRDPFTPT", "TRSPPRES",
               "TRCHILDNUM", "TUDIARYDAY"]
        df = pd.read_csv(z.open(name), usecols=use + tcols)
    # TUFNWGTP is the final weight for every year except 2020, which uses TU20FWGT
    df = df.copy()
    df["_wt"] = np.where(df.TUFNWGTP > 0, df.TUFNWGTP, df.TU20FWGT)
    df = df[df.TUYEAR.isin(cfg.get("years", [2021, 2022, 2023, 2024])) & (df._wt > 0)].reset_index(drop=True)
    out = atus_keys(df.TEAGE, df.TESEX, df.PEEDUCA, df.TELFS, df.TRDPFTPT, df.TRSPPRES, df.TRCHILDNUM)
    sums = {g: df[[c for c in tcols if any(c.startswith(pf) for pf in prefixes)]].sum(axis=1)
            for g, prefixes in ATUS_GROUPS.items()}
    out = pd.concat([out, pd.DataFrame(sums)], axis=1)
    out["screen"] = out["tv"] + out["games_computer"]
    out["weekend"] = df.TUDIARYDAY.isin([1, 7])
    out["caseid"] = df.TUCASEID.astype("int64")
    out["_w"] = df._wt
    return out


# ------------------------------------------------------------------ ATUS activity diaries (timestamps)
# Hour-by-hour minutes per activity group for each diary day (4am to 4am), from atusact-0324.zip.
# Used for the REAL daily rhythm of each POPULACE person (their matched weekday and weekend donor).
RHYTHM_GROUPS = ["sleep", "work", "screen", "leisure", "social", "shopping", "exercise", "eating",
                 "chores", "childcare", "travel", "personal_care", "other"]


def rhythm_group(code: pd.Series) -> np.ndarray:
    c = code.astype("int64").astype(str).str.zfill(6)
    t1, t2 = c.str[:2], c.str[:4]
    return np.select(
        [t2 == "0101", t1 == "05", c.isin(["120303", "120304", "120307", "120308"]), t2 == "1201",
         t1 == "12", t1 == "07", t1 == "13", t1 == "11", t1 == "02", t1 == "03", t1 == "18", t1 == "01"],
        ["sleep", "work", "screen", "social", "leisure", "shopping", "exercise", "eating", "chores",
         "childcare", "travel", "personal_care"], "other")


def read_atus_rhythms(raw: Path, caseids=None) -> tuple[np.ndarray, np.ndarray]:
    """(caseids, minutes[case, hour 0-23, group]) as uint8, hour = clock hour. Only 2021-24 diaries
    (or just `caseids`) are kept."""
    with zipfile.ZipFile(raw / "atusact-0324.zip") as z:
        name = next(n for n in z.namelist() if n.endswith(".dat"))
        df = pd.read_csv(z.open(name), usecols=["TUCASEID", "TUSTARTTIM", "TUACTDUR24", "TRCODEP"])
    df = df[df.TUCASEID // 10**10 >= 2021]
    if caseids is not None:
        df = df[df.TUCASEID.isin(set(int(c) for c in caseids))]
    hh = df.TUSTARTTIM.str.slice(0, 2).astype(int)
    mm = df.TUSTARTTIM.str.slice(3, 5).astype(int)
    start = (hh * 60 + mm - 240) % 1440                      # minutes since 4am
    dur = df.TUACTDUR24.clip(lower=0).to_numpy()
    g = pd.Series(rhythm_group(df.TRCODEP)).map({k: i for i, k in enumerate(RHYTHM_GROUPS)}).to_numpy()
    ids, inv = np.unique(df.TUCASEID.to_numpy(), return_inverse=True)
    out = np.zeros((len(ids), 24, len(RHYTHM_GROUPS)), dtype=np.float32)
    st = start.to_numpy()
    for off in range(0, 1440, 60):                           # spread each activity over clock hours
        lo, hi = np.maximum(st, off), np.minimum(st + dur, off + 60)
        m = hi > lo
        hour = (off // 60 + 4) % 24
        np.add.at(out, (inv[m], hour, g[m]), (hi - lo)[m])
    return ids, np.clip(np.round(out), 0, 60).astype(np.uint8)


def rhythm_features(mins: np.ndarray) -> dict:
    """Real daily-rhythm answers from one diary day per person (mins: people x 24 x groups)."""
    G = {k: i for i, k in enumerate(RHYTHM_GROUPS)}
    sleep = mins[:, :, G["sleep"]].astype(float)
    order = list(range(4, 24)) + list(range(0, 4))            # diary day: 4am .. 4am
    s = sleep[:, order]
    awake = s < 30                                             # mostly awake in that hour
    wake_i = np.where(awake[:, :14].any(1), awake[:, :14].argmax(1), 13)      # first awake hour 4am-6pm
    late = s[:, 14:]                                           # 6pm .. 4am
    bed_i = np.where((late >= 30).any(1), (late >= 30).argmax(1), 9)
    wake_h = (np.array(order)[wake_i]).astype(float)
    bed_h = np.array(order[14:])[bed_i].astype(float)
    scr = mins[:, :, G["screen"]].astype(float)
    parts = {"Morning (6am-noon)": range(6, 12), "Afternoon (noon-6pm)": range(12, 18),
             "Evening (6-11pm)": range(18, 23), "Late night (11pm-6am)": [23, 0, 1, 2, 3, 4, 5]}
    tot = scr.sum(1)
    by = np.stack([scr[:, list(h)].sum(1) for h in parts.values()], 1)
    peak = np.where(tot >= 30, np.array(list(parts))[by.argmax(1)], "Little or no screen time")
    shop = mins[:, :, G["shopping"]].astype(float)
    shop_peak = np.where(shop.sum(1) >= 10,
                         np.where(shop[:, 6:17].sum(1) >= shop[:, 17:23].sum(1), "Daytime", "Evening"), "No shopping that day")
    return dict(wake=wake_h, bed=bed_h, screen_peak=peak, evening_screen_share=np.where(tot > 0, by[:, 2] / np.maximum(tot, 1), 0),
                shop_time=shop_peak)


# ------------------------------------------------------------------ CE diary (one week of purchases)
def read_ce_diary(raw: Path) -> pd.DataFrame:
    """One row per household diary week (diary25.zip): matching keys + real shopping habits."""
    with zipfile.ZipFile(raw / "diary25.zip") as z:
        fm = pd.concat([pd.read_csv(z.open(n), usecols=["NEWID", "FINLWT21", "AGE_REF", "FAM_SIZE", "REGION", "FINCBEFX"],
                                    low_memory=False)
                        for n in sorted(z.namelist()) if re.search(r"/fmld\d+\.csv$", n)])
        ex = pd.concat([pd.read_csv(z.open(n), usecols=["NEWID", "COST", "UCC", "EXPNWKDY"], low_memory=False)
                        for n in sorted(z.namelist()) if re.search(r"/expd\d+\.csv$", n)])
    ex = ex[ex.COST > 0]
    grp = ex.UCC // 10000
    ex = ex.assign(away=(grp == 19), home=grp.between(1, 18), weekend=ex.EXPNWKDY.isin([1, 7]))
    a = ex.groupby("NEWID").agg(items=("COST", "size"), spend=("COST", "sum"), days=("EXPNWKDY", "nunique"),
                                away=("away", "sum"), home_days=("EXPNWKDY", lambda d: 0))
    a["away_spend"] = ex[ex.away].groupby("NEWID").COST.sum()
    a["home_days"] = ex[ex.home].groupby("NEWID").EXPNWKDY.nunique()
    a["weekend_items"] = ex[ex.weekend].groupby("NEWID").size()
    a = a.fillna(0)
    df = fm.drop_duplicates("NEWID").merge(a, left_on="NEWID", right_index=True, how="inner")
    df = df[df.FINLWT21 > 0].reset_index(drop=True)
    out = pd.DataFrame(index=df.index)
    out["income_band"] = band(df.FINCBEFX, INC_EDGES, INC_LABELS)
    out["age_band"] = band(df.AGE_REF, AGE_EDGES, AGE_LABELS)
    out["hh_size"] = np.select([df.FAM_SIZE <= 1, df.FAM_SIZE == 2, df.FAM_SIZE <= 4], ["1", "2", "3-4"], "5+")
    out["region"] = pd.to_numeric(df.REGION, errors="coerce").map(REGION)
    out["shopping_days"] = band(df.days, [0, 2, 4, 6, 8], ["0-1 days", "2-3 days", "4-5 days", "6-7 days"])
    out["grocery_days"] = band(df.home_days, [0, 1, 2, 3, 8], ["None", "1 day", "2 days", "3+ days"])
    out["items_week"] = band(df["items"], [0, 10, 25, 50, 1e9], ["<10", "10-24", "25-49", "50+"])
    out["spend_week"] = band(df.spend, [0, 100, 250, 500, 1e12], ["<$100", "$100-250", "$250-500", "$500+"])
    share = np.where(df.spend > 0, df.away_spend / df.spend.clip(lower=1), 0)
    out["eat_out_share"] = band(share, [0, 0.0001, 0.1, 0.25, 1.01], ["None", "<10%", "10-25%", "25%+"])
    wk = np.where(df["items"] > 0, df.weekend_items / df["items"].clip(lower=1), 0)
    out["weekend_share"] = band(wk, [0, 0.2, 0.4, 0.6, 1.01], ["<20%", "20-40%", "40-60%", "60%+"])
    out["newid"] = df.NEWID.astype("int64")
    out["_w"] = df.FINLWT21
    return out


CE_DIARY_QUESTIONS = {
    "shopping_days": "On how many days in a week did the household buy anything? (one real diary week)",
    "grocery_days": "On how many days in a week did the household buy groceries?",
    "items_week": "How many separate items did the household buy in a week?",
    "spend_week": "How much did the household spend in a diary week (excluding big bills)?",
    "eat_out_share": "Share of the week's spending on eating out",
    "weekend_share": "Share of the week's purchases made on Saturday or Sunday",
}
ATUS_RHYTHM_QUESTIONS = {
    "wake_weekday": "What time do you usually wake up on a weekday? (real time diary)",
    "bed_weekday": "What time do you usually go to sleep on a weekday? (real time diary)",
    "screen_peak": "When in the day do you spend most of your screen time? (real time diary)",
    "shop_time": "When do you go shopping on a typical day? (real time diary)",
}


# ------------------------------------------------------------------ BLS: spending (CE interview)
CE_GROUPS = {"food_home": "GROCER",     # FDHOME is empty in the Interview survey; GROCER = groceries
             "food_away": "FDAWAY", "housing": "HOUS", "transport": "TRANS",
             "health": "HEALTH", "entertainment": "ENTERT", "apparel": "APPAR", "education": "EDUCA"}
CE_SHARE_BANDS = {
    "food_away": ([0, 0.02, 0.05, 0.08, 1.01], ["<2%", "2-5%", "5-8%", "8%+"]),
    "entertainment": ([0, 0.02, 0.05, 0.08, 1.01], ["<2%", "2-5%", "5-8%", "8%+"]),
    "health": ([0, 0.04, 0.08, 0.15, 1.01], ["<4%", "4-8%", "8-15%", "15%+"]),
    "transport": ([0, 0.08, 0.15, 0.25, 1.01], ["<8%", "8-15%", "15-25%", "25%+"]),
    "food_home": ([0, 0.06, 0.10, 0.15, 1.01], ["<6%", "6-10%", "10-15%", "15%+"]),
    "housing": ([0, 0.25, 0.35, 0.50, 1.01], ["<25%", "25-35%", "35-50%", "50%+"]),
}
CE_TOTAL_BANDS = ([0, 30_000, 50_000, 75_000, 100_000, 1e12], ["<$30k", "$30-50k", "$50-75k", "$75-100k", "$100k+"])


def read_ce(raw: Path, cfg: dict) -> pd.DataFrame:
    frames = []
    with zipfile.ZipFile(raw / "intrvw25.zip") as z:
        for name in sorted(n for n in z.namelist() if re.search(r"/fmli\d+x?\.csv$", n)):
            head = pd.read_csv(z.open(name), nrows=0).columns
            want = ["NEWID", "FINLWT21", "AGE_REF", "FAM_SIZE", "REGION", "FINCBTXM", "TOTEXPPQ", "TOTEXPCQ"] + \
                   [p + q for p in CE_GROUPS.values() for q in ("PQ", "CQ")]
            frames.append(pd.read_csv(z.open(name), usecols=[c for c in want if c in head], low_memory=False))
    df = pd.concat(frames, ignore_index=True)
    tot = (df.TOTEXPPQ.fillna(0) + df.TOTEXPCQ.fillna(0)) * 4            # one quarter -> a year
    df = df[(tot > 1000) & (df.FINLWT21 > 0)].reset_index(drop=True)
    tot = tot[tot > 1000].reset_index(drop=True)
    out = pd.DataFrame(index=df.index)
    out["age_band"] = band(df.AGE_REF, AGE_EDGES, AGE_LABELS)
    out["income_band"] = band(df.FINCBTXM, INC_EDGES, INC_LABELS)
    out["hh_size"] = np.select([df.FAM_SIZE <= 1, df.FAM_SIZE == 2, df.FAM_SIZE <= 4], ["1", "2", "3-4"], "5+")
    out["region"] = pd.to_numeric(df.REGION, errors="coerce").map(REGION)
    out["total_spend"] = band(tot, *CE_TOTAL_BANDS)
    for g, p in CE_GROUPS.items():
        share = (df[p + "PQ"].fillna(0) + df[p + "CQ"].fillna(0)) * 4 / tot
        out["share_" + g] = share.clip(0, 1).round(3)
        if g in CE_SHARE_BANDS:
            out[g] = band(share.clip(0, 1), *CE_SHARE_BANDS[g])
    out["_w"] = df.FINLWT21
    return out


# ------------------------------------------------------------------ Twin-2K-500
# 2,058 US adults who each answered 500+ questions (Toubia et al. 2025, CC BY 4.0). Unlike the
# other surveys, the SAME person answered politics, religion, personality and money games, so
# its within-person links are real. Big Five scoring: BFI-44 (John & Srivastava 1999), items in
# their standard order in QID25; "R" = reverse-keyed.
BFI = {"extraversion": "1 6R 11 16 21R 26 31R 36", "agreeableness": "2R 7 12R 17 22 27R 32 37R 42",
       "conscientiousness": "3 8R 13 18R 23R 28 33 38 43R", "neuroticism": "4 9R 14 19 24R 29 34R 39",
       "openness": "5 10 15 20 25 30 35R 40 41R 44"}
LIKERT5 = {"Disagree strongly": 1, "Disagree a little": 2, "Neither agree nor disagree": 3,
           "Agree a little": 4, "Agree strongly": 5}
TWIN_QUESTIONS = {
    "extraversion": "Big Five personality: extraversion (talkative, outgoing, energetic)",
    "agreeableness": "Big Five personality: agreeableness (kind, trusting, cooperative)",
    "conscientiousness": "Big Five personality: conscientiousness (thorough, organized, reliable)",
    "neuroticism": "Big Five personality: neuroticism (worries, tense, moody)",
    "openness": "Big Five personality: openness (curious, imaginative, artistic)",
    "spending_style": "Spending habits: tightwad (hard to spend) or spendthrift (hard to stop spending)?",
    "overspend": "How often do you have trouble limiting your spending?",
    "underspend": "How often do you have trouble spending money, even on things you need?",
    "lose_weight": "Are you purposely trying to lose weight by eating less?",
    "vaccine": "A deadly flu: would you take a vaccine that has a smaller risk of its own?",
    "dictator_give": "Given $5 to split with an anonymous stranger, how much would you give?",
    "trust_send": "Trust game: how much of $5 would you send to a stranger (it triples; they may send some back)?",
    "risk_taking": "Money gambles: how often you pick a 50/50 lottery over a sure amount",
    "value_wealth": "How important to you: WEALTH (financially successful)",
    "value_tradition": "How important to you: TRADITION (respect for family and cultural values)",
    "value_excitement": "How important to you: EXCITEMENT (adventure, risk, an exciting life)",
}


def read_twin(raw: Path, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """One row per Twin-2K-500 person: matching keys, bridge answers and the kept answers.
    The depression and symptom checklists are left out on purpose."""
    f = raw / cfg.get("responses", "twin_wave1_3_response_label.csv")
    d = pd.read_csv(f, low_memory=False)
    T = pd.DataFrame(index=d.index)
    # matching keys, in POPULACE's terms (coarser where Twin is coarser)
    T["age4"] = d["QID13"]
    T["sex"] = d["QID12"]
    T["edu4"] = d["QID14"].map({"Less than high school": "HS or less", "High school graduate": "HS or less",
                                "Some college, no degree": "Some college", "Associate's degree": "Some college",
                                "College graduate/some postgrad": "Bachelor's", "Postgraduate": "Graduate"})
    T["inc3"] = d["QID21"].map({"Less than $30,000": "<$50k", "$30,000-$50,000": "<$50k",
                                "$50,000-$75,000": "$50-100k", "$75,000-$100,000": "$50-100k",
                                "$100,000 or more": "$100k+"})
    T["region"] = d["QID11"].str.split(" ").str[0].replace({"Pacific": "West"})
    # bridges: the same ideas GSS asked
    T["party3"] = d["QID20"].map({"Democrat": "Democrat", "Republican": "Republican", "Independent": "Independent",
                                  "Something else": "Independent"})
    T["ideo3"] = d["QID22"].map({"Very liberal": "Liberal", "Liberal": "Liberal", "Moderate": "Moderate",
                                 "Conservative": "Conservative", "Very conservative": "Conservative"})
    T["attend3"] = d["QID19"].map({"Never": "Rarely/never", "Seldom": "Rarely/never",
                                   "A few times a year": "Sometimes", "Once or twice a month": "Sometimes",
                                   "Once a week": "Often", "More than once a week": "Often"})
    T["_w"] = 1.0                    # no survey weights; matching on demographics + bridges corrects the mix
    lmh = ["Low", "Mid", "High"]
    for trait, spec in BFI.items():
        parts = []
        for it in spec.split():
            v = d[f"QID25_{it.rstrip('R')}"].map(LIKERT5)
            parts.append(6 - v if it.endswith("R") else v)
        score = pd.concat(parts, axis=1).mean(axis=1)
        T[trait] = pd.qcut(score.rank(method="first"), 3, labels=lmh).astype(object)
    sp = pd.to_numeric(d["QID31"].astype(str).str.extract(r"(\d+)\s*$")[0], errors="coerce")
    T["spending_style"] = np.select([sp <= 4, sp <= 7, sp >= 8], ["Tightwad", "In between", "Spendthrift"], None)
    T.loc[sp.isna(), "spending_style"] = None
    T["overspend"], T["underspend"] = d["QID32"], d["QID33"]
    T["lose_weight"] = d["QID148"]
    T["vaccine"] = d["QID291"].str.extract(r"^I would (definitely not|probably not|probably|definitely) take")[0] \
        .map({"definitely": "Definitely take", "probably": "Probably take", "probably not": "Probably not",
              "definitely not": "Definitely not"})
    give = pd.to_numeric(d["QID224"].str.extract(r"\$(\d) to the other")[0], errors="coerce")
    T["dictator_give"] = np.select([give == 0, give <= 1, give == 2, give >= 3],
                                   ["Gave $0", "Gave $1", "Gave $2", "Gave $3+"], None)
    T.loc[give.isna(), "dictator_give"] = None
    sent = pd.to_numeric(d["QID117"].str.extract(r"send \$(\d)")[0], errors="coerce")
    T["trust_send"] = np.select([sent == 0, sent <= 2, sent <= 4, sent == 5],
                                ["Sent $0", "Sent $1-2", "Sent $3-4", "Sent all $5"], None)
    T.loc[sent.isna(), "trust_send"] = None
    lot = [c for c in d.columns if c.startswith("QID250_")]
    picks = (d[lot].apply(pd.to_numeric, errors="coerce") == 1).sum(axis=1)
    T["risk_taking"] = pd.qcut(picks.rank(method="first"), 3, labels=lmh).astype(object)
    for col, i in (("value_wealth", 1), ("value_tradition", 23), ("value_excitement", 15)):
        v = pd.to_numeric(d[f"QID29_{i}"].astype(str).str.extract(r"(\d+)\s*$")[0], errors="coerce")
        T[col] = np.select([v <= 4, v <= 6, v >= 7], ["Not important (1-4)", "Somewhat (5-6)", "Very (7-9)"], None)
        T.loc[v.isna(), col] = None
    return T, dict(TWIN_QUESTIONS)


# ------------------------------------------------------------------ FINRA NFCS 2024 (State-by-State)
# 25,539 US adults, national weight wgt_n2. Free download from the FINRA Investor Education Foundation.
# Adds the first real data on scams: targeted in the past year, and whether money was lost.
NFCS_QUESTIONS = {
    "fraud": "Targeted in a financial fraud or scam in the past year, and did you lose money?",
    "fraud_targeted": "Do you believe you were targeted in a financial fraud or scam in the past year?",
    "p2p_phone": "How often do you use your mobile device to transfer money to another person?",
    "mobile_pay": "How often do you use your mobile device to pay for something in person (store, gas station)?",
    "fin_literacy": "Financial literacy quiz: correct answers out of 5 (interest, inflation, bonds, mortgage, diversification)",
    "fin_knowledge_self": "How would you rate your overall financial knowledge (1 very low - 7 very high)?",
    "risk_willing": "When thinking of your financial investments, how willing are you to take risks (1-10)?",
    "bills_difficulty": "In a typical month, how difficult is it to cover your expenses and pay all your bills?",
    "cover_2000": "How confident are you that you could come up with $2,000 if an unexpected need arose within the next month?",
    "credit_record": "How would you rate your current credit record?",
    "debt_collector": "Have you been contacted by a debt collection agency in the past 12 months?",
    "overdraw": "Do you (or your spouse/partner) overdraw your checking account occasionally?",
    "ai_advice": "Would you be interested in getting financial advice from AI (artificial intelligence)?",
}


def _nfcs_dta(raw: Path, cfg: dict):
    f = raw / cfg.get("file", "nfcs_2024_sxs.zip")
    with zipfile.ZipFile(f) as z:
        name = next(n for n in z.namelist() if n.endswith(".dta") and "State Data" in n)
        import io
        return pd.read_stata(io.BytesIO(z.read(name)), convert_categoricals=True)


def read_nfcs(raw: Path, cfg: dict, rng) -> tuple[pd.DataFrame, dict]:
    d = _nfcs_dta(raw, cfg)
    bad = {"Don't know", "Prefer not to say"}
    clean = lambda s: s.astype(object).where(~s.astype(object).isin(bad))
    N = pd.DataFrame(index=d.index)
    N["_w"] = d["wgt_n2"].astype(float)
    w = N["_w"].to_numpy()
    N["age6"] = d["A3Ar_w"].astype(str)
    N["sex"] = d["A50A"].astype(str)
    N["education"] = d["A5_2015"].astype(str).map({
        "Did not complete high school": "Less than high school",
        "High school graduate - regular high school diploma": "High school",
        "High school graduate - GED or alternative credential": "High school",
        "Some college, no degree": "Some college/associate", "Associate's degree": "Some college/associate",
        "Bachelor's degree": "Bachelor's", "Post graduate degree": "Graduate degree"})
    N["income_band"] = d["A8_2021"].astype(str).map({
        "Less than $15,000": "<$25k", "At least $15,000 but less than $25,000": "<$25k",
        "At least $25,000 but less than $35,000": "$25-50k", "At least $35,000 but less than $50,000": "$25-50k",
        "At least $50,000 but less than $75,000": "$50-75k", "At least $75,000 but less than $100,000": "$75-100k",
        "At least $100,000 but less than $150,000": "$100-150k", "At least $150,000 but less than $200,000": "$150k+",
        "At least $200,000 but less than $300,000": "$150k+", "$300,000 or more": "$150k+"})
    N["region"] = d["CENSUSREG"].astype(str)
    # bridges to answers POPULACE already has (Fed SHED / GSS)
    sat = pd.to_numeric(clean(d["J1"]).astype(str).str.extract(r"^(\d+)")[0], errors="coerce")
    N["fin3"] = tertile(sat, list(range(1, 11)), w, rng)
    N["ef"] = clean(d["J5"])
    N["bnpl"] = clean(d["G60"])
    N["banked"] = clean(d["B1"])
    # answers kept
    t, lost = clean(d["J65"]), clean(d["J66"])
    N["fraud"] = np.select([t == "No", (t == "Yes") & (lost == "Yes"), (t == "Yes") & (lost == "No")],
                           ["Not targeted", "Lost money", "Targeted, lost nothing"], None)
    N.loc[(t == "Yes") & lost.isna(), "fraud"] = "Targeted, loss unknown"
    N["fraud_targeted"] = t
    N["p2p_phone"], N["mobile_pay"] = clean(d["B42"]), clean(d["B31"])
    right = {"M6": "More than $102", "M7": "Less than today", "M8": "They will fall", "M9": "True", "M10": "False"}
    score = sum((d[c].astype(str) == v).astype(int) for c, v in right.items())
    N["fin_literacy"] = np.select([score <= 1, score <= 3], ["0-1 right", "2-3 right"], "4-5 right")
    num = lambda c: pd.to_numeric(clean(d[c]).astype(str).str.extract(r"^(\d+)")[0], errors="coerce")
    k = num("M4")
    N["fin_knowledge_self"] = np.select([k <= 3, k <= 5, k >= 6], ["Low (1-3)", "Mid (4-5)", "High (6-7)"], None)
    N.loc[k.isna(), "fin_knowledge_self"] = None
    r = num("J2")
    N["risk_willing"] = np.select([r <= 3, r <= 6, r >= 7], ["Low (1-3)", "Mid (4-6)", "High (7-10)"], None)
    N.loc[r.isna(), "risk_willing"] = None
    for col, src in (("bills_difficulty", "J4"), ("cover_2000", "J20"), ("credit_record", "J32"),
                     ("debt_collector", "G38"), ("overdraw", "B4"), ("ai_advice", "B61")):
        N[col] = clean(d[src])
    N = N.replace({None: np.nan})
    return N, dict(NFCS_QUESTIONS)


def assoc(x: pd.Series, y: pd.Series, w) -> float:
    """Cramer's V between two answers (weighted)."""
    ok = (x.notna() & y.notna()).to_numpy()
    if ok.sum() < 30:
        return 0.0
    t = pd.crosstab(x[ok], y[ok], values=w[ok], aggfunc="sum").fillna(0).to_numpy(float)
    if min(t.shape) < 2:
        return 0.0
    n = t.sum()
    e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / n
    return float(np.sqrt(((t - e) ** 2 / np.where(e > 0, e, 1)).sum() / n / (min(t.shape) - 1)))


def weighted_shares(values: pd.Series, w=None) -> dict:
    ok = values.notna()
    if not ok.any():
        return {}
    if w is None:
        s = values[ok].value_counts(normalize=True)
    else:
        s = pd.Series(w[ok.to_numpy()], index=values[ok].index).groupby(values[ok]).sum()
        s = s / s.sum()
    return {str(k): round(float(v), 4) for k, v in s.sort_values(ascending=False).items()}


def build(cfg_path: Path, raw: Path, n: int, seed: int, min_donors: int = 5, log=print, out_dir: Path | None = None):
    C = load_yaml(cfg_path)
    rng = np.random.default_rng(seed)
    log("backbone: Census ACS")
    P = read_acs(raw, n, rng, log)
    code = {}          # column -> {source, question}
    for c in P.columns:
        if c != "person_id":
            code[c] = dict(source="acs", question=c.replace("_", " "))
    S = C["sources"]
    demo = ["age_band", "education", "income_band", "sex", "race_eth", "marital", "employment", "region"]

    # --- GSS core: one donor
    log("GSS: reading")
    G, gtraits, _ = read_gss(raw, S["gss"], rng, log)
    collapse = {"race_eth": {"Asian (non-Hispanic)": "Other/multiple (non-Hispanic)"}}
    R = P[demo].copy()
    for k, m in collapse.items():
        R[k] = R[k].replace(m)
    core = [c for c in S["gss"]["core"] if c in G]
    pos, lev = hotdeck(R, G, demo, "_w", rng, min_donors)
    work = ["fin3", "health3"] + ["a_" + c for c in core]
    for c in core + work:
        P[("gss_" + c) if c in core else c] = G[c].to_numpy()[pos]
    P["match_gss_core"] = lev
    for c in core:
        code["gss_" + c] = dict(source="gss", question=gtraits[c], block="core")
    log(f"  core matched; median keys used {int(np.median(lev))}/{len(demo)}")
    # --- GSS split-ballot items: for each, the 2 core answers that best predict it
    #     (measured in GSS) + demographics
    n_anchor = int(S["gss"].get("anchors_per_item", 2))
    items = [c for c in S["gss"]["items"] if c in G]
    lev_all, chosen = [], {}
    for c in items:
        donors = G[G[c].notna()].reset_index(drop=True)
        wv = donors["_w"].to_numpy()
        score = sorted(((assoc(donors["a_" + k], donors[c], wv), k) for k in core), reverse=True)
        anc = [k for v, k in score[:n_anchor]]
        chosen[c] = anc
        keys = ["a_" + k for k in anc] + ["age_band", "education", "income_band", "sex", "race_eth", "marital",
                                          "region"]
        R2 = P[keys].copy()
        for k, m in collapse.items():
            if k in R2:
                R2[k] = R2[k].replace(m)
        pos, lev = hotdeck(R2, donors, keys, "_w", rng, min_donors)
        P["gss_" + c] = donors[c].to_numpy()[pos]
        code["gss_" + c] = dict(source="gss", question=gtraits[c], block="split ballot",
                                donors=int(len(donors)), matched_with=anc + ["demographics"])
        lev_all.append(lev / len(keys))
    P["match_gss_items"] = np.mean(lev_all, axis=0).round(2)
    keys = ["2 best core answers", "age_band", "education", "income_band", "sex", "race_eth", "marital", "region"]
    log(f"  {len(items)} split-ballot items matched")

    # --- SHED: one donor, demographics + bridges
    log("SHED: reading")
    H, straits = read_shed(raw, S["shed"], rng)
    skeys = ["income_band", "fin3", "age_band", "education", "health3", "employment", "sex", "race_eth",
             "marital", "region"]
    R3 = P[skeys].copy()
    for k, m in collapse.items():
        R3[k] = R3[k].replace(m)
    pos, lev = hotdeck(R3, H, skeys, "_w", rng, min_donors)
    for c, q in straits.items():
        P["shed_" + c] = H[c].to_numpy()[pos]
        code["shed_" + c] = dict(source="shed", question=q)
    P["match_shed"] = lev

    # --- NHANES: one donor, demographics + health bridge
    log("NHANES: reading")
    N, ntraits = read_nhanes(raw, S["nhanes"], rng)
    nkeys = ["age_band", "sex", "health3", "education", "pov_band", "race_eth", "marital"]
    R4 = P[nkeys].copy()
    R4["education"] = R4["education"].replace({"Bachelor's": "Bachelor's+", "Graduate degree": "Bachelor's+"})
    pos, lev = hotdeck(R4, N, nkeys, "_w", rng, min_donors)
    for c, q in ntraits.items():
        P["nhanes_" + c] = N[c].to_numpy()[pos]
        code["nhanes_" + c] = dict(source="nhanes", question=q)
    P["match_nhanes"] = lev
    keysets_extra = {}
    # --- ATUS: a weekday donor and a weekend donor -> a typical day (5 weekdays + 2 weekend days)
    if (raw / "atussum-0324.zip").exists() and "atus" in S:
        log("ATUS: reading")
        A = read_atus(raw, S["atus"])
        akeys = ["age_band", "sex", "employment", "kids", "education", "married"]
        RA = P[["age_band", "sex", "employment", "education"]].copy()
        RA["kids"] = P["children_in_household"].fillna("No")
        RA["married"] = np.where(P["marital"] == "Married", "Married", "Not married")
        mins = {}
        levs = []
        for wk, share in ((False, 5 / 7), (True, 2 / 7)):
            D = A[A.weekend == wk].reset_index(drop=True)
            pos, lev = hotdeck(RA, D, akeys, "_w", rng, min_donors)
            levs.append(lev)
            P["atus_weekend_id" if wk else "atus_weekday_id"] = D["caseid"].to_numpy()[pos]
            for g in list(ATUS_GROUPS) + ["screen"]:
                mins[g] = mins.get(g, 0) + share * D[g].to_numpy()[pos]
        for g, (edges, labels) in ATUS_BANDS.items():
            P["atus_" + g] = band(pd.Series(mins[g]), edges, labels).to_numpy()
            code["atus_" + g] = dict(source="atus", question=S["atus"]["items"].get(g, g))
        for g in ("sleep", "work", "screen", "socializing", "exercise", "chores", "childcare", "travel"):
            P[f"atus_{g}_min"] = np.round(mins[g]).astype(int)
            code[f"atus_{g}_min"] = dict(source="atus", question=S["atus"]["items"].get(g, g) + " (minutes, typical day)")
        P["match_atus"] = np.minimum(*levs)
        keysets_extra["atus"] = akeys
        donors_extra = {"atus": A}
        log(f"  {len(A):,} diaries 2021-24; typical day = 5/7 weekday donor + 2/7 weekend donor")
        code["atus_weekday_id"] = dict(source="atus", question="ATUS case id of the matched weekday diary (for the real daily rhythm)")
        code["atus_weekend_id"] = dict(source="atus", question="ATUS case id of the matched weekend diary")
        if (raw / "atusact-0324.zip").exists():
            log("ATUS activity diaries: reading timestamps")
            ids, M = read_atus_rhythms(raw)
            where = {c: i for i, c in enumerate(ids)}
            wd = np.array([where.get(int(c), -1) for c in P["atus_weekday_id"]])
            ok = wd >= 0
            f = rhythm_features(M[np.where(ok, wd, 0)])
            hr = lambda h: (f"{int(h) % 12 or 12}{'am' if h % 24 < 12 else 'pm'}")
            wake = np.select([f["wake"] < 6, f["wake"] < 7, f["wake"] < 8, f["wake"] < 9],
                             ["Before 6am", "6-7am", "7-8am", "8-9am"], "9am or later")
            bed_h = np.where(f["bed"] < 12, f["bed"] + 24, f["bed"])
            bed = np.select([bed_h < 22, bed_h < 23, bed_h < 24], ["Before 10pm", "10-11pm", "11pm-midnight"], "After midnight")
            for k, v in (("wake_weekday", wake), ("bed_weekday", bed), ("screen_peak", f["screen_peak"]), ("shop_time", f["shop_time"])):
                P["atus_" + k] = np.where(ok, v, None)
                code["atus_" + k] = dict(source="atus", question=ATUS_RHYTHM_QUESTIONS[k])
            if out_dir is not None:
                Path(out_dir).mkdir(parents=True, exist_ok=True)
                used = np.isin(ids, np.concatenate([P["atus_weekday_id"].to_numpy(), P["atus_weekend_id"].to_numpy()]))
                meta = A.drop_duplicates("caseid").set_index("caseid").reindex(ids[used])
                np.savez_compressed(Path(out_dir) / "atus_rhythms.npz", caseids=ids[used], minutes=M[used],
                                    groups=np.array(RHYTHM_GROUPS), weekend=meta["weekend"].fillna(False).to_numpy(bool),
                                    age_band=meta["age_band"].astype(str).to_numpy().astype("U16"),
                                    employment=meta["employment"].astype(str).to_numpy().astype("U32"),
                                    weight=meta["_w"].fillna(0).to_numpy(float))
            log(f"  {len(ids):,} timestamped diary days saved (atus_rhythms.npz); {ok.mean():.0%} of people linked")
        else:
            log("ATUS activity diaries: atusact-0324.zip not in data/raw - real daily rhythm skipped")
    else:
        donors_extra = {}
        log("ATUS: atussum-0324.zip not in data/raw (download in a browser; see fetch_data.py) - skipped")
    # --- CE: one household donor
    if (raw / "intrvw25.zip").exists() and "ce" in S:
        log("CE: reading")
        E = read_ce(raw, S["ce"])
        ekeys = ["income_band", "age_band", "hh_size", "region"]
        RE = P[["income_band", "age_band", "region"]].copy()
        hs = pd.to_numeric(P["household_size"], errors="coerce")
        RE["hh_size"] = np.select([hs <= 1, hs == 2, hs <= 4], ["1", "2", "3-4"], "5+")
        pos, lev = hotdeck(RE, E, ekeys, "_w", rng, min_donors)
        for c in ["total_spend"] + list(CE_SHARE_BANDS) + ["share_" + g for g in CE_GROUPS]:
            P["ce_" + c] = E[c].to_numpy()[pos]
            code["ce_" + c] = dict(source="ce", question=S["ce"]["items"].get(c, c.replace("_", " ")))
        P["match_ce"] = lev
        keysets_extra["ce"] = ekeys
        donors_extra["ce"] = E
        log(f"  {len(E):,} household-quarters (2025 interviews)")
    else:
        log("CE: intrvw25.zip not in data/raw (download in a browser; see fetch_data.py) - skipped")
    # --- CE diary: one household diary week (real purchases, by day)
    if (raw / "diary25.zip").exists():
        log("CE diary: reading")
        DY = read_ce_diary(raw)
        RD = P[["income_band", "age_band", "region"]].copy()
        hs = pd.to_numeric(P["household_size"], errors="coerce")
        RD["hh_size"] = np.select([hs <= 1, hs == 2, hs <= 4], ["1", "2", "3-4"], "5+")
        dkeys = ["income_band", "age_band", "hh_size", "region"]
        pos, lev = hotdeck(RD, DY, dkeys, "_w", rng, min_donors)
        for c in CE_DIARY_QUESTIONS:
            P["ced_" + c] = DY[c].to_numpy()[pos]
            code["ced_" + c] = dict(source="ce_diary", question=CE_DIARY_QUESTIONS[c])
        P["ced_id"] = DY["newid"].to_numpy()[pos]
        code["ced_id"] = dict(source="ce_diary", question="CE diary NEWID of the matched household week")
        P["match_ced"] = lev
        keysets_extra["ce_diary"] = dkeys
        donors_extra["ce_diary"] = DY
        log(f"  {len(DY):,} household diary weeks (2025)")
    else:
        log("CE diary: diary25.zip not in data/raw (download in a browser; see fetch_data.py) - skipped")
    # --- Twin-2K-500: one whole-person donor, matched on the bridges first (party, ideology, church)
    tw = S.get("twin") or {}
    if tw and (raw / tw.get("responses", "twin_wave1_3_response_label.csv")).exists():
        log("Twin-2K-500: reading")
        T, ttraits = read_twin(raw, tw)
        tkeys = ["party3", "ideo3", "attend3", "age4", "sex", "edu4", "inc3", "region"]
        RT = pd.DataFrame(index=P.index)
        pid = P["gss_partyid"].astype(str)
        RT["party3"] = np.select([pid.str.contains("democrat") & ~pid.str.startswith("independent"),
                                  pid.str.contains("republican") & ~pid.str.startswith("independent"),
                                  pid.str.startswith("independent") | (pid == "other party")],
                                 ["Democrat", "Republican", "Independent"], None)
        pv = P["gss_polviews"].astype(str)
        RT["ideo3"] = np.select([pv.str.contains("liberal"), pv.str.startswith("moderate"),
                                 pv.str.contains("conservative")], ["Liberal", "Moderate", "Conservative"], None)
        RT["attend3"] = P["gss_attend"].map({
            "never": "Rarely/never", "less than once a year": "Rarely/never", "about once or twice a year": "Rarely/never",
            "several times a year": "Sometimes", "about once a month": "Sometimes", "2-3 times a month": "Sometimes",
            "nearly every week": "Often", "every week": "Often", "several times a week": "Often"})
        RT["age4"] = P["age_band"].map({"18-24": "18-29", "25-34": "30-49", "35-44": "30-49", "45-54": "50-64",
                                        "55-64": "50-64", "65-74": "65+", "75+": "65+"})
        RT.loc[P["age_band"] == "25-34", "age4"] = np.where(rng.random(int((P["age_band"] == "25-34").sum())) < 0.5,
                                                             "18-29", "30-49")    # 25-29 vs 30-34: about half each
        RT["sex"] = P["sex"]
        RT["edu4"] = P["education"].map({"Less than high school": "HS or less", "High school": "HS or less",
                                         "Some college/associate": "Some college", "Bachelor's": "Bachelor's",
                                         "Graduate degree": "Graduate"})
        RT["inc3"] = P["income_band"].map({"<$25k": "<$50k", "$25-50k": "<$50k", "$50-75k": "$50-100k",
                                           "$75-100k": "$50-100k", "$100-150k": "$100k+", "$150k+": "$100k+"})
        RT["region"] = P["region"]
        RT = RT.replace({None: np.nan})
        pos, lev = hotdeck(RT, T, tkeys, "_w", rng, min_donors)
        for c, q in ttraits.items():
            P["twin_" + c] = T[c].to_numpy()[pos]
            code["twin_" + c] = dict(source="twin", question=q)
        P["match_twin"] = lev
        keysets_extra["twin"] = tkeys
        donors_extra["twin"] = T
        log(f"  {len(T):,} people; each POPULACE person borrows one whole Twin person "
            f"(median {int(np.median(lev))}/{len(tkeys)} keys matched)")
    elif tw:
        log("Twin-2K-500: twin_wave1_3_response_label.csv not in data/raw (python fetch_data.py --only twin) - skipped")
    # --- FINRA NFCS: scams, money habits, literacy; bridged on money satisfaction, savings, BNPL, banking
    nf = S.get("nfcs") or {}
    if nf and (raw / nf.get("file", "nfcs_2024_sxs.zip")).exists():
        log("FINRA NFCS: reading")
        N, nq = read_nfcs(raw, nf, rng)
        nkeys = ["fin3", "ef", "bnpl", "age6", "sex", "education", "income_band", "region", "banked"]
        RN = pd.DataFrame(index=P.index)
        RN["fin3"] = P["fin3"]
        RN["ef"] = P["shed_EF1"]
        RN["bnpl"] = P["shed_BNPL1"]
        RN["banked"] = P["shed_BK1"]
        RN["age6"] = P["age_band"].replace({"65-74": "65+", "75+": "65+"})
        for c in ("sex", "education", "income_band", "region"):
            RN[c] = P[c]
        RN = RN.replace({None: np.nan})
        pos, lev = hotdeck(RN, N, nkeys, "_w", rng, min_donors)
        for c, q in nq.items():
            P["nfcs_" + c] = N[c].to_numpy()[pos]
            code["nfcs_" + c] = dict(source="nfcs", question=q)
        P["match_nfcs"] = lev
        keysets_extra["nfcs"] = nkeys
        donors_extra["nfcs"] = N
        log(f"  {len(N):,} people; median {int(np.median(lev))}/{len(nkeys)} keys matched")
    elif nf:
        log("FINRA NFCS: nfcs_2024_sxs.zip not in data/raw (python fetch_data.py --only nfcs) - skipped")
    # the bridges were working columns, not traits
    P = P.drop(columns=work)
    for c in ["match_gss_core", "match_gss_items", "match_shed", "match_nhanes", "match_atus", "match_ce", "match_ced", "match_twin", "match_nfcs"]:
        if c in P:
            code[c] = dict(source="build", question="how many matching keys the donor shared (more = closer match)")
    donors = dict(gss=G, shed=H, nhanes=N, **donors_extra)
    keysets = dict(gss_core=demo, gss_items=keys, shed=skeys, nhanes=nkeys, **keysets_extra)
    code["_anchors"] = chosen
    return P, code, donors, keysets, C
