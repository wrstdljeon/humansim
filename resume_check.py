"""Digital-career resume check: how ready is this resume for a job or a posting, compared with real people in it?

    python resume_check.py my_resume.pdf --job "statistician"        # rate (Claude, ~$0.10, once) + compare
    python resume_check.py my_resume.pdf --suggest                    # which jobs is this resume closest to?
    python resume_check.py --ratings data/me/resume/ratings_XXXX.json --job "accountant"   # no AI: reuse/edit
    python resume_check.py my_resume.pdf --posting job_ad.txt                  # vs a real posting (posting twin)
    python resume_check.py my_resume.pdf --posting job_ad.txt --job "data analyst"   # set the base job yourself
    python resume_check.py --postings my_postings/                   # rank a folder of postings, full reports for top 3
    python resume_check.py --job "accountant"                         # leave out the resume: uses your saved twin
    python resume_check.py other_resume.pdf --twin daniel            # a second twin; yours ('me') is not touched
    python resume_check.py --twin daniel --postings my_postings/      # use it
    python resume_check.py --twins                                    # list your twins
    python resume_check.py --postings my_postings/one_job.txt         # one posting: full report + how to close gaps
    python resume_check.py --posting job.txt --what-if "Programming=5, Verilog"   # test changes, nothing saved
    python resume_check.py --posting job.txt --plan                   # + Claude's job-specific plan (cached)
    python resume_check.py --history                                  # your match with each posting over time
    python resume_check.py --posting job.txt --letter --interview     # + cover letter draft and interview prep (Claude)
    python resume_check.py linkedin_profile.pdf --twin linkedin       # LinkedIn: More > Save to PDF, rate it as a twin
    python resume_check.py --compare-twin linkedin                    # what your LinkedIn undersells vs your resume
    python resume_check.py --forget-twin daniel                       # delete a twin, its history and reports
    python resume_check.py --forget-all                               # delete all career personal data (asks first)
    python resume_check.py examples/resume_teacher.txt --job statistician --backend mock    # test, no API key

A digital-career twin = a resume rated once on all 68 O*NET skills and knowledge areas, saved to
data/me/twins/<name>.json (default name 'me'; a real rating saves it automatically, replacing a twin of the same
name, whose old copy is kept as <name>.prev.json). Edit any level.

Needs python build_careers.py first. Accepts .txt, .md, .pdf (pip install pypdf), .docx (pip install python-docx).
Reports go to output/resume_check/; ratings (editable) to data/me/resume/ (kept out of Git).

Three kinds of numbers, kept apart:
  NEED    what the job needs, level 0-7 (O*NET, rated by job analysts and workers)
  YOU     what your resume shows, level 0-7 (rated by Claude with a quote from your resume; edit if wrong)
  PEOPLE  what real people in jobs like it look like (Census ACS, PIAAC tested skills, CPS job moves)
"""
from __future__ import annotations

import argparse
import io
import contextlib
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from humansim import resume as RS  # noqa: E402
from humansim.bls import BLS, soc6  # noqa: E402
from humansim.careers import MIN_MOVES  # noqa: E402

OUT = ROOT / "output/resume_check"
TWINS = ROOT / "data/me/twins"                     # your digital-career twins: <name>.json (default name "me")
OLD_TWIN = ROOT / "data/me/career_twin.json"        # before named twins; moved to twins/me.json on first run
DOC_TYPES = {".txt", ".md", ".pdf", ".docx"}

# PIAAC measures next to the O*NET items they speak to
PIAAC_FOR = {
    "Reading Comprehension (skill)": ("piaac_reading_l3", "read at level 3+", "piaac_reading_at_work_high", "reading"),
    "Writing (skill)": (None, None, "piaac_writing_at_work_high", "writing"),
    "Mathematics (skill)": ("piaac_numbers_l3", "use numbers at level 3+", "piaac_numbers_at_work_high", "numbers"),
    "Mathematics (knowledge)": ("piaac_numbers_l3", "use numbers at level 3+", "piaac_numbers_at_work_high", "numbers"),
    "Computers and Electronics (knowledge)": (None, None, "piaac_computer_at_work_high", "computers"),
    "Programming (skill)": (None, None, "piaac_computer_at_work_high", "computers"),
    "Complex Problem Solving (skill)": ("piaac_problem_top_third", "are in the top third at problem solving", None, None),
    "Active Learning (skill)": (None, None, "piaac_learning_at_work_high", "learning new things"),
    "Persuasion (skill)": (None, None, "piaac_influencing_at_work_high", "persuading or teaching"),
    "Instructing (skill)": (None, None, "piaac_influencing_at_work_high", "persuading or teaching"),
}


def people_note(key: str, r) -> str:
    m = PIAAC_FOR.get(key)
    if not m or "piaac_reading_l3" not in r or r.piaac_reading_l3 != r.piaac_reading_l3:
        return ""
    parts = []
    if m[0] and r[m[0]] == r[m[0]]:
        parts.append(f"{r[m[0]]:.0%} {m[1]}")
    if m[2] and r[m[2]] == r[m[2]]:
        parts.append(f"job uses {m[3]} {RS.heavy(r[m[2]])} ({r[m[2]]:.0%} a lot)")
    return "; ".join(parts)


def money(x):
    return f"${x:,.0f}" if x == x else "-"


def pairs(js):
    try:
        return json.loads(js) if isinstance(js, str) else []
    except ValueError:
        return []


def pick_job(q: str):
    import careers_lookup as CL
    _, _, _, titles, allocc, _ = CL.load()
    r = CL.search(q, allocc, titles, 1)
    if not len(r):
        sys.exit(f"no job matches '{q}' (python careers_lookup.py --search ...)")
    return r.iloc[0].onet_code, r.iloc[0].title


# ---------- BLS: outlook, what employers require, local pay ----------

_BLS = None
AREA = {"query": None}                                  # --area, else the place named in the posting


def bls():
    global _BLS
    if _BLS is None:
        _BLS = BLS(RS.CAREERS) if any(RS.CAREERS.glob("bls_*.parquet")) else False
    return _BLS or None


def area_from_posting(text: str | None):
    """'Seattle, WA' near the top of a posting -> its OEWS metro (or state)."""
    B = bls()
    if not B or not text:
        return None
    for city, st in re.findall(r"([A-Z][A-Za-z .'-]{2,30}),\s*([A-Z]{2})\b", text[:800]):
        a = B.area(city.strip().split("  ")[-1])
        if a is not None and a.area_title.endswith(st) or (a is not None and f"-{st}" in a.area_title):
            return a
    return None


def current_area(P: dict | None = None):
    B = bls()
    if not B:
        return None, ""
    if AREA["query"]:
        a = B.area(AREA["query"])
        return a, "" if a is not None else f" (no local pay found for '{AREA['query']}')"
    a = area_from_posting((P or {}).get("_text"))
    return a, " (from the posting)" if a is not None else ""


def pct(v):
    """BLS publishes '>99.5' and '<0.5'; say so instead of rounding to 100% or 0%."""
    return "over 99%" if v >= 99.5 else "under 1%" if 0 < v < 0.5 else f"{v:.0f}%"


def growth_words(g, avg):
    if g is None or g != g:
        return ""
    if g < 0:
        return "shrinking"
    if avg and g >= 2 * avg:
        return "much faster than average"
    return "faster than average" if avg and g > avg else "slower than average"


def spread(w) -> str:
    """'(25th $X, 75th $Y)', or a note when BLS publishes the same value at the median and above."""
    if w.wage_p25 != w.wage_p25 or w.wage_p25 is None:
        return ""
    if w.wage_p75 == w.wage_median:
        return (f" (25th {money(w.wage_p25)}; the published figure is the same for the median and 75th percentile "
                "here, so treat the upper end as uncertain)")
    return f" (25th {money(w.wage_p25)}, 75th {money(w.wage_p75)})"


def bls_section(code: str, L: list, P: dict | None = None):
    B = bls()
    if not B:
        return
    pr, rq = B.projections(code), B.requirements(code)
    if pr is not None:
        avg = B.proj.loc["000000"].growth_pct if "000000" in B.proj.index else None
        grp = "" if pr.exact else f" (for the wider group '{pr.title}')"
        open_ = f", about {pr.openings_per_year * 1000:,.0f} openings a year" if pr.openings_per_year == pr.openings_per_year else ""
        way_in = "; ".join(f"{lab}: {v if v != 'None' else 'none'}" for lab, v in (("entry education", pr.entry_education),
                                                       ("related experience", pr.related_experience),
                                                       ("on-the-job training", pr.on_the_job_training))
                           if isinstance(v, str) and v and v != "—")
        L.append(f"- **Outlook ({eval_period(B) or 'next 10 years'}){grp}:** "
                 f"employment {pr.growth_pct:+.1f}% ({growth_words(pr.growth_pct, avg)}; all jobs {avg:+.1f}%)"
                 f"{open_}. Typical way in: {way_in}.")
    if rq is None and B.ors is not None:
        L.append("- **What employers require:** no figures published for this job.")
    if rq is not None:
        grp = "" if rq.exact else f" (for the wider group '{rq.ors_title}')"
        bits = []
        for col, lab in (("license_required", "a license"), ("certification_required", "a certification"),
                         ("credential_required", "any credential")):
            if rq[col] == rq[col] and rq[col] is not None:
                bits.append(f"{lab} {pct(rq[col])}")
        if rq.experience_required == rq.experience_required and rq.experience_required is not None:
            days = rq.experience_days_median
            bits.append(f"prior experience {pct(rq.experience_required)}"
                        + (f" (median {days / 365:.1f} years)" if days == days and days else ""))
        edu = [(lv, rq[f"edu_{lv}"]) for lv in ("None", "High school", "Associate's", "Bachelor's", "Master's",
                                                "Professional", "Doctorate") if rq[f"edu_{lv}"] == rq[f"edu_{lv}"]
               and rq[f"edu_{lv}"] is not None and rq[f"edu_{lv}"] >= 5]
        if edu:
            bits.append("minimum education " + ", ".join(f"{'none' if lv == 'None' else lv} {pct(v)}" for lv, v in edu))
        if rq.telework_available == rq.telework_available and rq.telework_available is not None:
            bits.append(f"telework available {pct(rq.telework_available)}")
        L.append(f"- **What employers require{grp}:** share of "
                 "jobs requiring " + "; ".join(bits) + ".")
    w = B.wages(code)
    if w is not None:
        a, how = current_area(P)
        loc = ""
        if a is not None:
            wl = B.wages(code, a.area)
            loc = (f"; {a.area_title}{how}: median {money(wl.wage_median)}" + spread(wl)
                   if wl is not None and wl.wage_median == wl.wage_median else f"; {a.area_title}{how}: not published")
        elif how:
            loc = how
        top = " (or more: the top of the published range)" if w.median_topcoded else ""
        L.append(f"- **Pay:** US median {money(w.wage_median)}{top}"
                 f"{spread(w)}{loc}. Add `--area Seattle` (or a state "
                 "like WA) for local pay." if a is None else
                 f"- **Pay:** US median {money(w.wage_median)}{top}"
                 f"{spread(w)}{loc}.")


def _meta(B, name, key):
    m = re.search(rf"'{key}': '([^']*)'", B.meta.get(name) or "")
    return m.group(1) if m else ""


def eval_period(B):
    return _meta(B, "projections", "period")


def ors_year(B):
    return _meta(B, "ors", "year")


def oews_year(B):
    return _meta(B, "oews", "year")


def ors_degree_share(code: str, req: str):
    """Share of these jobs (ORS) whose minimum education is at least `req`; None if unknown."""
    B = bls()
    rq = B.requirements(code) if B else None
    if rq is None:
        return None
    ladder = ["None", "High school", "Associate's", "Bachelor's", "Master's", "Professional", "Doctorate"]
    m = {"Less than high school": "None", "High school": "High school", "Some college": "High school",
         "Associate's": "Associate's", "Bachelor's": "Bachelor's", "Master's": "Master's",
         "Professional degree": "Professional", "Doctorate": "Doctorate"}.get(req)
    if not m:
        return None
    vals = [rq[f"edu_{lv}"] for lv in ladder]
    if all(v is None or v != v for v in vals):
        return None
    i = ladder.index(m)
    return sum(v for v in vals[i:] if v == v and v is not None) / 100.0


def license_line(R: dict, code: str):
    """'Get it' line when most employers require a license or certification (ORS)."""
    B = bls()
    rq = B.requirements(code) if B else None
    if rq is None:
        return None
    lic, cert = rq.license_required, rq.certification_required
    kind = ("license", lic) if lic == lic and lic is not None and lic >= 50 else \
        ("certification", cert) if cert == cert and cert is not None and cert >= 50 else None
    if not kind:
        return None
    text = (R.get("resume_text") or " ".join(v.get("evidence", "") for v in R["ratings"].values())).lower()
    shown = re.search(r"licen[cs]|certif|registered|board.certified", text)
    return (f"- **{kind[0].capitalize()}:** employers require one for {pct(kind[1])} of these jobs. "
            + ("Your resume mentions one; name it exactly as the license or certification is called."
               if shown else "Your resume doesn't show one; if you don't hold it, it's likely a hard requirement "
                             "that skills can't replace."))


def people_section(R: dict, r, occ, T, L: list, P: dict | None = None):
    p = R.get("person") or {}
    L.append("## Among people in jobs like this\n")
    if "piaac_reading_l3" in r and r.piaac_reading_l3 == r.piaac_reading_l3:
        uses = [f"{lab} {RS.heavy(r[c])} ({r[c]:.0%} a lot)" for c, lab in
                (("piaac_reading_at_work_high", "reading"), ("piaac_writing_at_work_high", "writing"),
                 ("piaac_numbers_at_work_high", "numbers"), ("piaac_computer_at_work_high", "computers"))
                if c in r and r[c] == r[c]]
        L.append(f"- **Tested skills:** "
                 f"{r.piaac_reading_l3:.0%} read at level 3+, {r.piaac_numbers_l3:.0%} use numbers at level 3+, "
                 f"{r.piaac_problem_top_third:.0%} are in the top third at problem solving. The job uses "
                 + ", ".join(uses) + ".")
    else:
        L.append("- **Tested skills:** too few people tested in this job's group to show.")
    deg = r.share_bachelor + r.share_graduate
    band = RS.edu_band(p.get("highest_education"))
    same_or_more = {"less than bachelor's": 1.0, "bachelor's": deg, "graduate": r.share_graduate}.get(band)
    lvl = {"bachelor's": "a bachelor's or more", "graduate": "a graduate degree (master's or more)",
           "less than bachelor's": "your level or more"}.get(band, "your level or more")
    edu_line = (f"your {p.get('highest_education')}: {same_or_more:.0%} of them have {lvl}"
                if same_or_more is not None else "your degree level: not found in the resume")
    L.append(f"- **Who does it:** "
             f"{deg:.0%} have a bachelor's or more ({r.share_graduate:.0%} graduate); {edu_line}.")
    fields = pairs(r.top_degree_fields)
    if fields:
        mine = (p.get("degree_field") or "").lower()
        hit = [a for a, _ in fields if mine and (mine in a.lower() or a.lower() in mine)]
        L.append("  Top degree fields: " + ", ".join(f"{a} ({b:.0%})" for a, b in fields)
                 + (f". Yours ({p.get('degree_field')}) is one of them." if hit else
                    f". Yours: {p.get('degree_field') or 'not found'}."))
    L.append(f"  Full-time wages: 25th {money(r.wage_p25)}, median {money(r.wage_median)}, 75th {money(r.wage_p75)}. "
             f"Preparation: job zone {int(r.job_zone)} of 5 ({r.job_zone_label}).")
    came = pairs(r.came_from)
    n_moves = int(r.came_from_moves_sampled) if r.came_from_moves_sampled == r.came_from_moves_sampled else 0
    if came and n_moves >= MIN_MOVES:
        L.append(f"- **Where people come from:** "
                 + ", ".join(f"{a} ({b:.0%})" for a, b in came) + ".")
    elif came:
        L.append("- **Where people come from:** too few job changes seen to show.")
    cur = p.get("current_title")
    if cur and len(T) and n_moves >= MIN_MOVES:
        try:
            ccode, ctitle = pick_job(cur)
            crow = occ.set_index("onet_code").loc[ccode] if ccode in set(occ.onet_code) else None
            if crow is not None and crow.acs_soc != r.acs_soc:
                d = T[(T.from_soc == crow.acs_soc) & (T.to_soc == r.acs_soc)]
                L.append(f"  From your current job ('{cur}' -> {ctitle}): " +
                         (f"{d.iloc[0].share_of_entrants:.0%} of people moving in came from it." if len(d) else
                          "none of the sampled moves came from it (a rare route, or too few to see)."))
        except SystemExit:
            pass
    bls_section(r.name, L, P)


def report_job(R: dict, code: str, occ, el, T, L: list):
    if code not in set(occ.onet_code):
        import careers_lookup as CL
        o, e, g, _, allocc, t = CL.load()
        CL.show(code, o, e, g, allocc, t)
        sys.exit("\nThis job has no O*NET skill ratings yet: pick one of the rated jobs above.")
    r = occ.set_index("onet_code").loc[code]
    G = RS.gaps(R, code, el)
    met = int(G.meets.sum())
    p = R.get("person") or {}
    L.append(f"# Resume check: {r.title}\n")
    L.append(f"**You meet {met} of the {len(G)} skills and knowledge areas this job really uses** (importance 3+ of 5; "
             f"\"meet\" = your level within {RS.MEETS} of the job's).\n")
    L.append("## Needs vs your resume\n")
    L.append("| Skill / knowledge | Job needs (0-7) | Your resume shows | Gap | People in jobs like this | Evidence in your resume |")
    L.append("|---|---|---|---|---|---|")
    for _, x in G.iterrows():
        gap = f"+{x.gap:.1f} to go" if not x.meets else "met"
        L.append(f"| {x.key} | {x.level:.1f} | {x.you:.1f} | {gap} | {people_note(x.key, r)} | {x.evidence or '-'} |")
    L.append("")
    people_section(R, r, occ, T, L, None)
    todo = G[~G.meets].head(5)
    if len(todo):
        L.append("\n## Biggest gaps first\n")
        for _, x in todo.iterrows():
            L.append(f"- **{x.key}:** {x.you:.1f} -> {x.level:.1f}. {people_note(x.key, r)}".rstrip(". ") + ".")
    L.append("\n## How to read this\n")
    L.append("- *Job needs* are the average for the job; real people in it vary around them.")
    L.append("- *Your resume shows* is Claude's reading of the resume, with the line it used. A resume undersells "
             "skills it doesn't describe: raise any level you can back up, in the ratings file, and re-run.")
    L.append("- *People in jobs like this* are measured: tested skills, degrees and wages of real workers in the "
             "job's group. They describe the group, not a hiring bar.")


EDU_SHARE = {"Bachelor's": lambda r: r.share_bachelor + r.share_graduate, "Master's": lambda r: r.share_graduate,
             "Professional degree": lambda r: r.share_graduate, "Doctorate": lambda r: r.share_graduate}


def tool_match(a: str, have: list[str]) -> bool:
    a = a.lower()
    return any(a in h.lower() or h.lower() in a for h in have if len(h) > 1)


SENIORITY = r"\b(senior|sr\.?|staff|principal|lead|junior|jr\.?|chief|head of|associate|distinguished|[ivx]+|\d)\b"


def title_variants(title: str) -> list[str]:
    """'Senior ML Infrastructure Engineer (MLOps)' -> also 'ML Infrastructure Engineer', 'Machine Learning
    Infrastructure Engineer', 'Infrastructure Engineer': O*NET titles rarely carry seniority or an AI/ML prefix."""
    core = re.split(r"[,(|/]| - | \u2013 ", title)[0].strip()       # "Data Analyst, Education Programs" -> "Data Analyst"
    plain = re.sub(r"\s+", " ", re.sub(SENIORITY, " ", core, flags=re.I)).strip()
    out = [title, core, plain, re.sub(r"\bML\b", "Machine Learning", plain),
           re.sub(r"^(AI|ML|GenAI|Generative AI|Machine Learning)\s+", "", plain, flags=re.I)]
    return list(dict.fromkeys(t for t in out if t))


def base_for_posting(P: dict, title: str, occ, el, quiet: bool = False):
    """Among jobs whose titles fit the posting's title, the one whose O*NET needs are closest to what the posting
    asks (mean level difference on the posting's items). Titles alone are ambiguous ('Data Analyst' is an
    alternate title of 9 O*NET jobs)."""
    import careers_lookup as CL
    _, _, _, titles, allocc, _ = CL.load()
    cand = pd.concat([CL.search(t, allocc, titles, 10) for t in title_variants(title)])
    cand = cand.sort_values("score", ascending=False).drop_duplicates("onet_code")
    cand = cand[cand.score >= cand.score.max() * 0.5]
    if not P["asks"]:
        return pick_job(title)
    rated = set(occ.onet_code)
    pool = [(c, t) for c, t in zip(cand.onet_code, cand.title) if c in rated]
    if not pool:          # title matches only jobs without skill ratings (e.g. Data Scientists 15-2051.00):
        for n in (7, 4):  # use rated jobs in the same detailed group (15-2051), then the same minor group (15-20)
            heads = {c[:n] for c in cand.onet_code.head(3)}
            pool = [(c, t) for c, t in zip(occ.onet_code, occ.title) if c[:n] in heads]
            if pool:
                break
        pool = pool or list(zip(occ.onet_code, occ.title))
        if not quiet:
            print(f"\n'{title}' matches no job with O*NET skill ratings; using the closest rated job in the same family.")
    rows = []
    for code, t in pool:
        e = el[el.onet_code == code].set_index("key").level
        d = sum(abs(v["level"] - float(e.get(k, 0.0))) for k, v in P["asks"].items()) / len(P["asks"])
        rows.append((d, code, t))
    rows.sort()
    if quiet:
        return rows[0][1], rows[0][2]
    print("\nBase job for the posting (closest O*NET needs to what it asks, among jobs with a matching title):")
    for d, code, t in rows[:5]:
        print(f"  {'->' if code == rows[0][1] else '  '} {t} ({code}): average level difference {d:.2f}")
    return rows[0][1], rows[0][2]


def posting_compare(R: dict, P: dict, code: str, el) -> pd.DataFrame:
    """The posting twin next to your twin: one row per item, with your level, the gap and whether you meet it."""
    N = RS.posting_needs(P, code, el)
    N["you"] = N.key.map(lambda k: R["ratings"].get(k, {}).get("level", 0.0))
    N["resume"] = N.key.map(lambda k: R["ratings"].get(k, {}).get("evidence", ""))
    N["gap"] = (N.need - N.you).round(1)
    N["meets"] = N.gap <= RS.MEETS
    return N.sort_values(["meets", "gap"], ascending=[True, False])


def degree_ok(R: dict, P: dict):
    req, mine = P["posting"].get("required_education"), (R.get("person") or {}).get("highest_education")
    if not req:
        return None
    if mine not in RS.EDU_ORDER:
        return False
    return RS.EDU_ORDER.index(mine) >= RS.EDU_ORDER.index(req)


def match_score(N: pd.DataFrame) -> float:
    """Share of the posting twin you meet; the posting's own required asks count double, nice-to-haves half."""
    w = N.source.map(lambda s: 2.0 if s == "posting" else 1.0) * N.preferred.map(lambda p: 0.5 if p else 1.0)
    return float((w * N.meets).sum() / w.sum()) if len(N) else 0.0


_CURRENT: dict = {}                                   # current-title lookups, cached per run


def current_job(R: dict, occ):
    """The rated O*NET job closest to the resume's current title (seniority words and AI/ML prefixes dropped)."""
    import careers_lookup as CL
    t = (R.get("person") or {}).get("current_title")
    if not t:
        return None, None
    if t in _CURRENT:
        return _CURRENT[t]
    if "lookup" not in _CURRENT:
        with contextlib.redirect_stdout(io.StringIO()):
            _CURRENT["lookup"] = CL.load()
    _, _, _, titles, allocc, _ = _CURRENT["lookup"]
    with contextlib.redirect_stdout(io.StringIO()):
        cand = pd.concat([CL.search(v, allocc, titles, 5) for v in title_variants(t)])
    cand = cand[cand.onet_code.isin(set(occ.onet_code))].sort_values("score", ascending=False)
    _CURRENT[t] = (cand.iloc[0].onet_code, cand.iloc[0].title) if len(cand) else (None, None)
    return _CURRENT[t]


def anchor_for(key: str, level: float) -> str:
    """O*NET's example task for the anchor level nearest the target (what that level looks like)."""
    a = RS.elements().set_index("key").anchors.get(key, "")
    pts = [(int(m.group(1)), m.group(2).strip()) for m in re.finditer(r"(\d) = ([^;]+)", a)]
    if not pts:
        return ""
    v, t = min(pts, key=lambda x: (abs(x[0] - level), -x[0]))
    return f"level {v} looks like: \"{t}\""


def gap_kinds(R: dict, N: pd.DataFrame, occ, el):
    """Unmet items, each marked 'Show it' (your current job usually works at the needed level, so the resume probably
    undersells it) or 'Learn it' (a real gap)."""
    todo = N[~N.meets].copy()
    ccode, ctitle = current_job(R, occ)
    cur = el[el.onet_code == ccode].set_index("key").level if ccode else pd.Series(dtype=float)
    todo["at_work"] = todo.key.map(cur)
    todo["kind"] = (todo.at_work >= todo.need - RS.MEETS).map({True: "Show it", False: "Learn it"})
    return todo, ccode, ctitle


def improve_section(R: dict, P: dict, N: pd.DataFrame, code: str, occ, el, L: list):
    """Show it (resume undersells) / Learn it (real gaps) / Get it (tools, degree, years), plus what closing them does."""
    p, post = R.get("person") or {}, P["posting"]
    todo, ccode, ctitle = gap_kinds(R, N, occ, el)
    show = todo[todo.kind == "Show it"]
    learn = todo[todo.kind == "Learn it"].copy()
    learn["rank"] = learn.source.map(lambda s: 0 if s == "posting" else 2) + learn.preferred.astype(int)
    learn = learn.sort_values(["rank", "gap"])

    def lifted(keys):
        R2 = json.loads(json.dumps(R))
        for _, x in N[N.key.isin(keys)].iterrows():
            R2["ratings"][x.key]["level"] = max(R2["ratings"][x.key]["level"], x.need)
        return match_score(posting_compare(R2, P, code, el))

    base = match_score(N)
    L.append("## How to close the gaps\n")
    if not len(todo):
        L.append("You already meet everything in this posting twin. Make sure the resume says so in the posting's words.\n")
    L.append("### 1. Show it: your resume may undersell these\n")
    if len(show):
        L.append(f"Your current job ({ctitle}) usually uses these at the level this job needs. If you do, add a "
                 "resume line that shows it, then raise the level in your twin.\n")
        for _, x in show.iterrows():
            L.append(f"- **{x.key}:** your resume shows {x.you:.1f}; {ctitle} typically {x.at_work:.1f}; needed "
                     f"{x.need:.1f}. For scale, {anchor_for(x.key, x.need)}.")
    else:
        L.append(f"- None found: your current job (read as {ctitle}) doesn't usually use the missing items at this "
                 "level." if ccode else "- None found (your current job title wasn't recognized).")
    L.append("\n### 2. Learn it: real gaps, in order\n")
    if len(learn):
        L.append("The posting's own required asks first, then nice-to-haves, then what the job usually needs; smaller gaps first.\n")
        for _, x in learn.iterrows():
            why = "posting asks" + (" (nice to have)" if x.preferred else "") if x.source == "posting" else "the job usually needs"
            L.append(f"- **{x.key}** ({why}): {x.you:.1f} -> {x.need:.1f}. Target: {anchor_for(x.key, x.need)}.")
    else:
        L.append("- None.")
    L.append("\n### 3. Get it: tools and credentials\n")
    got = False
    have = p.get("tools") or []
    miss = [t for t in post.get("tools") or [] if not tool_match(t, have)]
    if miss:
        got = True
        L.append(f"- **Tools the posting names that your resume doesn't:** {', '.join(miss)}. If you've used them, "
                 "list them; if not, a small project with each is the usual way to show them.")
    ok = degree_ok(R, P)
    if ok is False:
        got = True
        L.append(f"- **Degree:** the posting requires {post.get('required_education')}; your resume shows "
                 f"{p.get('highest_education') or 'none'}. Skills alone won't pass a hard degree requirement.")
    yrs, mine = post.get("min_years_experience"), p.get("years_experience")
    if yrs and mine is not None and mine < yrs:
        got = True
        L.append(f"- **Experience:** asks {yrs:g}+ years; your resume shows {mine:g}.")
    lic = license_line(R, code)
    if lic:
        got = True
        L.append(lic)
    if not got:
        L.append("- Nothing missing: tools, degree and years all meet the posting.")
    L.append("\n### What closing them would do\n")
    steps = [("today", base)]
    if len(show):
        steps.append(("after Show it", lifted(show.key)))
    req = learn[(learn.source == "posting") & ~learn.preferred]
    if len(req):
        steps.append(("then the posting's required gaps", lifted(list(show.key) + list(req.key))))
    if len(todo):
        steps.append(("then everything", lifted(todo.key)))
    L.append("Match: " + " -> ".join(f"{v:.0%} {k}" for k, v in steps) + ".")
    L.append("Try one change first with `--what-if \"Programming=4\"` (no AI, nothing saved).\n")
    gap_value_section(R, todo, occ, el, L, P)


def resume_text_of(R: dict) -> str:
    """The resume itself if the twin kept it; else the resume lines it was rated from."""
    if R.get("resume_text"):
        return R["resume_text"]
    lines = sorted({v.get("evidence", "") for v in R["ratings"].values() if v.get("evidence")})
    return "RESUME LINES (the full resume text is not saved in this twin):\n- " + "\n- ".join(lines)


def ai_context(R: dict, P: dict, code: str, occ, el) -> tuple[dict, str]:
    """What every Claude step gets: computed gaps, strengths and the wish-list verdict, plus the posting text."""
    N = posting_compare(R, P, code, el)
    todo, _, ctitle = gap_kinds(R, N, occ, el)
    have = (R.get("person") or {}).get("tools") or []
    row = lambda x: dict(item=x.key, you=round(float(x.you), 1), need=round(float(x.need), 1),
                         asked_by_posting=bool(x.source == "posting"), posting_says=x.get("posting_evidence") or "")
    strong = N[(N.you - N.need) >= 1.0].sort_values("need", ascending=False).head(6)
    asks = N[(N.source == "posting") & N.typical.notna() & (N.need > N.typical + 0.5)]
    ctx = dict(
        base_job=occ.set_index("onet_code").loc[code].title, current_job=ctitle,
        wish_list_check=wish_list(R, P, N, occ, code)[1],
        strengths=[row(x) for _, x in strong.iterrows()],
        asks_more_than_usual=[row(x) for _, x in asks.iterrows()],
        show_it=[row(x) for _, x in todo[todo.kind == "Show it"].iterrows()],
        learn_it=[row(x) for _, x in todo[todo.kind == "Learn it"].assign(
            rank=lambda d: d.source.map(lambda v: 0 if v == "posting" else 2) + d.preferred.astype(int))
            .sort_values(["rank", "gap"]).iterrows()],
        tools_missing=[t for t in P["posting"].get("tools") or [] if not tool_match(t, have)],
        resume_lines=sorted({v.get("evidence", "") for v in R["ratings"].values() if v.get("evidence")})[:40])
    posting_text = P.get("_text") or "POSTING ASKS (full text not available):\n" + "\n".join(
        f"- {k}: {v.get('evidence', '')}" for k, v in P.get("asks", {}).items())
    if not R.get("resume_text"):
        print("(this twin has no saved resume text, so Claude works from the resume lines it was rated from; "
              "for better results, give the resume file too: python resume_check.py my_resume.pdf --twin me ...)")
    return ctx, posting_text


def plan_for(R: dict, P: dict, code: str, occ, el, backend: str, model: str) -> dict:
    ctx, posting_text = ai_context(R, P, code, occ, el)
    return RS.make_plan(resume_text_of(R), posting_text, ctx, backend, model)


def extras_for(R: dict, P: dict, code: str, occ, el, a) -> dict:
    out = {}
    if a.letter or a.interview:
        ctx, posting_text = ai_context(R, P, code, occ, el)
        for kind in ("letter", "interview"):
            if getattr(a, kind):
                out[kind] = RS.make_extra(kind, resume_text_of(R), posting_text, ctx, a.backend, a.model)
    return out


def extras_section(ex: dict, L: list):
    if ex.get("letter"):
        x = ex["letter"]
        L.append("## Cover letter draft (Claude)\n")
        L.append("A draft built only from your resume's facts; edit it into your own voice.\n")
        for para in (x.get("letter") or "").split("\n"):
            if para.strip():
                L.append("> " + para.strip() + "\n>")
        bad = [c for c in x.get("claims") or [] if not c.get("grounded")]
        if bad:
            L.append("\n**Check these sentences** (the resume words they cite weren't found):")
            for c in bad:
                L.append(f"- \"{c.get('sentence')}\"")
        L.append("")
    if ex.get("interview"):
        L.append("## Interview prep (Claude)\n")
        for i, q in enumerate(ex["interview"].get("questions") or [], 1):
            flag = "" if q.get("grounded") else " **(check: cites resume words that weren't found)**"
            L.append(f"{i}. **{q.get('question')}**  \n   *Why they ask:* {q.get('why_they_ask')}  \n"
                     f"   *Your answer:* {q.get('answer_outline')}{flag}")
        L.append("")


def plan_section(plan: dict, L: list):
    L.append("## Plan for this posting (Claude's suggestions)\n")
    L.append("Suggestions from Claude, built on the gap lists above. Every suggested line should rest on something "
             "your resume already says; check each one is true before you use it.\n")
    if plan.get("summary"):
        L.append(f"**Summary aimed at this posting:** {plan['summary']}\n")
    if plan.get("show_it"):
        L.append("### Resume lines to add (Show it)\n")
        for x in plan["show_it"]:
            flag = "" if x.get("grounded") else " **(check: the quoted resume words weren't found - make sure this is true)**"
            L.append(f"- **{x.get('item')}:** \"{x.get('resume_line')}\"  \n  *Based on your resume:* "
                     f"\"{x.get('based_on')}\"{flag}")
        L.append("")
    if plan.get("learn_it"):
        L.append("### What to learn, for this job (Learn it)\n")
        for x in plan["learn_it"]:
            L.append(f"- **{x.get('item')}:** {x.get('target')}  \n  *How:* {x.get('how')}  \n"
                     f"  *Then add:* \"{x.get('then_add')}\"")
        L.append("")
    if plan.get("keywords"):
        L.append("### Posting words to use (only if true)\n")
        for x in plan["keywords"]:
            L.append(f"- **{x.get('term')}** ({x.get('where')}): only if {x.get('only_if')}")
        L.append("")
    pr = plan.get("project") or {}
    if pr.get("title"):
        L.append(f"### One project that closes several gaps: {pr['title']}\n")
        if pr.get("covers"):
            L.append(f"Covers: {', '.join(pr['covers'])}.\n")
        for i, st in enumerate(pr.get("steps") or [], 1):
            L.append(f"{i}. {st}")
        if pr.get("resume_line_after"):
            L.append(f"\nWhen done, add: \"{pr['resume_line_after']}\"")
        L.append("")
    if plan.get("interview"):
        L.append("### Be ready for\n")
        for q in plan["interview"]:
            L.append(f"- {q}")
        L.append("")


# ---------- 1. apply-anyway signal: is the posting a wish list? ----------

def wish_list(R: dict, P: dict, N: pd.DataFrame, occ, code: str) -> tuple[str, str]:
    """Label + one-line verdict. A required ask you miss counts as 'above usual' when you already meet the level
    people in this job typically work at (O*NET) - the posting asks for more than the job usually needs."""
    req = N[(N.source == "posting") & ~N.preferred]
    miss = req[~req.meets]
    above = miss[miss.typical.notna() & (miss.you >= miss.typical - RS.MEETS)]
    deg = degree_ok(R, P)
    r = occ.set_index("onet_code").loc[code]
    req_edu = P["posting"].get("required_education")
    ors = ors_degree_share(code, req_edu) if req_edu else None
    if ors is not None:                     # employers' own minimums (BLS ORS): is the posting's bar unusual?
        edu_high = ors < 0.5
    else:
        edu_high = req_edu in RS.EDU_ORDER and RS.EDU_ORDER.index(req_edu) >= RS.EDU_ORDER.index("Master's") \
            and (r.share_graduate == r.share_graduate) and r.share_graduate < 0.5
    if deg is False and not edu_high:
        return "degree gap", (f"Real barrier: the posting requires {req_edu} and your resume shows less. "
                              "Skills alone rarely get past a hard degree requirement.")
    if not len(miss):
        return "apply", "You meet everything this posting requires. Apply."
    if len(above) == len(miss):
        note = f" Most employers don't require {req_edu} for this job either." if deg is False and edu_high else ""
        return "apply anyway", (f"Apply anyway: all {len(miss)} required asks you miss are above what this job "
                                "usually needs, and you meet the usual level on each. Many people hired into this "
                                f"job don't meet them either.{note}")
    if len(above):
        return "partly wish list", (f"Partly a wish list: {len(above)} of the {len(miss)} required asks you miss are "
                                    "above what this job usually needs (you meet the usual level); the others are "
                                    "real gaps for this kind of job.")
    return "real gaps", ("Real gaps: the required asks you miss are at the level this job usually needs, so they "
                         "are worth closing before or while applying.")


# ---------- 2. pay value of each gap ----------

REACH = 0.8                                            # a job is "within reach" when you meet 80%+ of what it uses


def _fit_all(levels: dict, E: pd.DataFrame) -> pd.Series:
    you = E.key.map(lambda k: levels.get(k, 0.0))
    ok = (E.level - you) <= RS.MEETS
    return (E.importance * ok).groupby(E.onet_code).sum() / E.importance.groupby(E.onet_code).sum()


def gap_value(R: dict, gaps: pd.DataFrame, occ, el, P: dict | None = None) -> pd.DataFrame:
    """For each gap: how many more jobs come within reach if you close it, and what they pay (Census medians)."""
    E = el[el.importance >= RS.MATTERS][["onet_code", "key", "level", "importance"]]
    levels = {k: v.get("level", 0.0) for k, v in R["ratings"].items()}
    # within reach also needs the job's typical education at or below yours (skills don't make you a dentist)
    rank = {**{e: i for i, e in enumerate(RS.EDU_ORDER)}, "Post-secondary certificate": 2, "Post-bachelor's certificate": 4,
            "Post-master's certificate": 5, "Post-doctoral training": 8}
    mine = rank.get((R.get("person") or {}).get("highest_education"))
    if mine is not None:
        okedu = occ[occ.education_typical.map(lambda e: rank.get(e, 99) <= mine)].onet_code
        E = E[E.onet_code.isin(set(okedu))]
    now = set(_fit_all(levels, E).loc[lambda s: s >= REACH].index)
    wage = occ.set_index("onet_code").wage_median                  # Census ACS, the fallback
    B = bls()
    if B is not None and B.oews is not None:                       # BLS OEWS: bigger samples, and local if --area
        a, _ = current_area(P)
        wm = B.wage_map(a.area if a is not None else None)
        wage = pd.Series({c: (B.wage_for(c, wm) or w) for c, w in wage.items()})
    rows = []
    for _, g in gaps.drop_duplicates("key").iterrows():
        lv = dict(levels)
        lv[g.key] = max(lv.get(g.key, 0.0), g.need)
        new = set(_fit_all(lv, E).loc[lambda s: s >= REACH].index) - now
        w = wage.reindex(list(new)).dropna()
        rows.append(dict(key=g.key, new_jobs=len(new), median=w.median() if len(w) else None,
                         examples=", ".join(occ.set_index("onet_code").reindex(
                             list(w.sort_values(ascending=False).index[:3])).title)))
    lv = dict(levels)                                   # all gaps together: skills often only pay off in bundles
    for _, g in gaps.iterrows():
        lv[g.key] = max(lv.get(g.key, 0.0), g.need)
    new = set(_fit_all(lv, E).loc[lambda s: s >= REACH].index) - now
    w = wage.reindex(list(new)).dropna()
    together = dict(new_jobs=len(new), median=w.median() if len(w) else None, examples=", ".join(
        occ.set_index("onet_code").reindex(list(w.sort_values(ascending=False).index[:3])).title))
    out = pd.DataFrame(rows)
    out.attrs["together"] = together
    out.attrs["now"] = len(now)
    out.attrs["now_median"] = wage.reindex(list(now)).dropna().median() if now else None
    return out.sort_values(["new_jobs", "median"], ascending=False) if len(out) else out


def gap_value_section(R: dict, todo: pd.DataFrame, occ, el, L: list, P: dict | None = None):
    if not len(todo):
        return
    V = gap_value(R, todo, occ, el, P)
    L.append("### What each gap is worth\n")
    nm = V.attrs.get("now_median")
    L.append(f"Today {V.attrs['now']} jobs are within reach (you meet 80%+ of what they use, and their typical "
             "education is at or below yours)"
             + (f", median full-time wage {money(nm)}" if nm else "") + ". Closing one gap adds:\n")
    L.append("| Gap | More jobs within reach | Their median wage | Best-paid examples |")
    L.append("|---|---|---|---|")
    for _, v in V.iterrows():
        L.append(f"| {v.key} | +{v.new_jobs} | {money(v['median']) if v['median'] else '-'} | {v.examples or '-'} |")
    t = V.attrs.get("together") or {}
    if len(V) > 1 and t:
        L.append(f"| **All of these together** | **+{t['new_jobs']}** | "
                 f"{money(t['median']) if t['median'] else '-'} | {t['examples'] or '-'} |")
    L.append("\nSkills often pay off only in bundles (e.g. programming plus statistics), so a gap worth +0 alone can "
             "still matter in the last row.")
    B = bls()
    a, _ = current_area(P)
    src = ("Median pay" + (f" in {a.area_title}" if a is not None and B is not None and B.oews is not None
                           else " (national)"))
    L.append(f"\n{src}, for the jobs as a whole, not a promise for you: one skill rarely decides a "
             "job, and pay depends on place, employer and seniority.\n")


# ---------- 3. progress over time ----------

def history_path(name: str) -> Path:
    return TWINS / "history" / f"{twin_path(name).stem}.jsonl"


def log_progress(name: str, posting: str, title: str, score: float, req: str):
    """One line per (twin, posting, day, result); the latest result of the day wins."""
    f = history_path(name)
    f.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []
    today = time.strftime("%Y-%m-%d")
    rows = [r for r in rows if not (r["posting"] == posting and r["date"] == today)]
    rows.append(dict(date=today, posting=posting, title=title, match=round(score, 4), required_met=req))
    f.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def progress_line(name: str, posting: str) -> str | None:
    f = history_path(name)
    if not f.exists():
        return None
    rows = [r for r in (json.loads(x) for x in f.read_text().splitlines() if x.strip()) if r["posting"] == posting]
    if len(rows) < 2:
        return None
    return "**Your progress on this posting:** " + " -> ".join(f"{r['match']:.0%} ({r['date']})" for r in rows[-6:])


def show_history(name: str):
    f = history_path(name)
    if not f.exists():
        print(f"No history for twin '{name}' yet. It starts with your first --posting or --postings run.")
        return
    rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    print(f"Progress of twin '{twin_path(name).stem}' (match with each posting over time):")
    for post in dict.fromkeys(r["posting"] for r in rows):
        rr = [r for r in rows if r["posting"] == post]
        print(f"  {rr[-1]['title'][:45]:45s} " + " -> ".join(f"{r['match']:.0%} ({r['date'][5:]})" for r in rr[-6:]))


# ---------- ATS check: posting words and basic format (no AI) ----------

STOP_ACRONYMS = {"US", "USA", "WA", "CA", "NY", "TX", "OR", "AM", "PM", "EOE", "EEO", "LLC", "INC", "HR", "OK", "ID",
                 "II", "III", "IV", "PTO", "FAQ", "AND", "THE", "FOR", "YOU", "OUR", "WE", "REMOTE"}


def _has(term: str, text: str) -> bool:
    return re.search(r"(?<![A-Za-z0-9])" + re.escape(term.lower()) + r"(?![A-Za-z0-9])", text) is not None


def ats_terms(posting_text: str, P: dict) -> list[str]:
    """Words an ATS search or a recruiter is likely to look for: tools O*NET knows, acronyms, the posting's tools."""
    low = posting_text.lower()
    def named(t):            # a plain capitalized word ("Reports") must appear capitalized mid-sentence to count
        if " " in t or not t[:1].isupper() or not t[1:].islower():
            return _has(t, low)
        return re.search(r"(?<![.!?:\-\n•*]\s)(?<![A-Za-z0-9])" + re.escape(t) + r"(?![A-Za-z0-9])", posting_text) is not None \
            and re.search(r"[a-z,]\s+" + re.escape(t) + r"(?![A-Za-z0-9])", posting_text) is not None
    found = {t for t in RS.software_vocab() if len(t) >= 3 and named(t)}
    found |= {a for a in re.findall(r"\b[A-Z][A-Z0-9+#/&]{1,6}\b", posting_text) if a not in STOP_ACRONYMS}
    found |= set(P["posting"].get("tools") or [])
    # drop a short form when its longer name is also there ("Excel" and "Microsoft Excel")
    out = sorted(found, key=len, reverse=True)
    keep = []
    for t in out:
        if not any(t.lower() != k.lower() and _has(t, k.lower()) for k in keep):
            keep.append(t)
    return sorted(keep, key=str.lower)


def ats_section(R: dict, P: dict, L: list):
    text = R.get("resume_text")
    posting_text = P.get("_text")
    if not posting_text:
        return
    L.append("## ATS check (words and format)\n")
    L.append("Before a person reads your resume, an applicant tracking system (ATS) usually parses it and recruiters "
             "search it by keywords. This checks the words and a few format basics; real ATS parsing varies.\n")
    have = (text or " ".join(v.get("evidence", "") for v in R["ratings"].values())).lower()
    have += " " + " ".join((R.get("person") or {}).get("tools") or []).lower()
    terms = ats_terms(posting_text, P)
    hit = [t for t in terms if _has(t, have)]
    miss = [t for t in terms if not _has(t, have)]
    if terms:
        L.append(f"- **Posting words found in your resume:** {len(hit)} of {len(terms)}"
                 + (f" ({', '.join(hit[:15])}{'...' if len(hit) > 15 else ''})." if hit else "."))
        if miss:
            L.append(f"- **Missing:** {', '.join(miss)}. Add the ones that are true, in the posting's exact words "
                     "(an ATS search for \"Tableau\" won't match \"dashboards\").")
    title = re.split(r"[,(|/]| - ", P["posting"].get("title") or "")[0]
    core = re.sub(r"\s+", " ", re.sub(SENIORITY, " ", title, flags=re.I)).strip()
    if core:
        L.append(f"- **Job title:** {'your resume uses' if _has(core, have) else 'your resume does not use'} "
                 f"\"{core}\"." + ("" if _has(core, have) else " If it honestly describes what you do or want, put "
                                    "it in your headline or summary; many ATS searches start with the title."))
    if not text:
        L.append("- *Format checks skipped: this twin has no saved resume text. Run with the resume file to include them.*\n")
        return
    words = len(text.split())
    checks = [
        ("Text can be read", words >= 150, f"{words} words extracted" if words >= 150 else
         f"only {words} words extracted - if it's a scanned or image PDF, an ATS may read nothing"),
        ("Email", bool(re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", text)), "add an email address"),
        ("Phone", bool(re.search(r"\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}", text)), "add a phone number"),
        ("Experience heading", bool(re.search(r"(?im)^\s*(work |professional )?(experience|employment|work history)\b", text)),
         "use a standard heading like \"Experience\""),
        ("Education heading", bool(re.search(r"(?im)^\s*education\b", text)), "use a standard heading like \"Education\""),
        ("Skills heading", bool(re.search(r"(?im)^\s*(technical )?skills\b", text)), "add a \"Skills\" section"),
        ("Dates", len(re.findall(r"\b(19|20)\d{2}\b", text)) >= 2, "give start and end years for each job"),
    ]
    bad = [f"{n} ({fix})" for n, ok, fix in checks if not ok]
    L.append("- **Format basics:** " + ("all passed (readable text, email, phone, standard headings, dates)."
                                       if not bad else "fix: " + "; ".join(bad) + "."))
    L.append("")


# ---------- compare two twins (e.g. your LinkedIn profile vs your resume) ----------

def compare_twins(A: dict, B: dict, a: str, b: str, L: list, gap: float = 1.0):
    """Items where one twin shows clearly less than the other: what that profile undersells."""
    rows = []
    for k in A["ratings"]:
        x, y = A["ratings"][k].get("level", 0.0), B["ratings"].get(k, {}).get("level", 0.0)
        if abs(x - y) >= gap:
            rows.append((k, x, y, A["ratings"][k].get("evidence", ""), B["ratings"].get(k, {}).get("evidence", "")))
    L.append(f"# Twin comparison: '{a}' vs '{b}'\n")
    L.append(f"Items where one shows at least {gap:g} level less than the other (levels 0-7). Same person, two "
             "documents: the lower one undersells you. Copy the evidence across where it's true.\n")
    for title, sel in ((f"'{b}' shows less than '{a}'", [r for r in rows if r[2] < r[1]]),
                       (f"'{a}' shows less than '{b}'", [r for r in rows if r[1] < r[2]])):
        L.append(f"## {title}\n")
        if not sel:
            L.append("- Nothing big.\n")
            continue
        L.append(f"| Skill / knowledge | {a} | {b} | Evidence in the higher one |")
        L.append("|---|---|---|---|")
        for k, x, y, ex, ey in sorted(sel, key=lambda r: -abs(r[1] - r[2])):
            L.append(f"| {k} | {x:.1f} | {y:.1f} | {(ex if x > y else ey) or '-'} |")
        L.append("")
    ta = set(t.lower() for t in (A.get("person") or {}).get("tools") or [])
    tb = set(t.lower() for t in (B.get("person") or {}).get("tools") or [])
    if ta - tb:
        L.append(f"**Tools in '{a}' but not '{b}':** {', '.join(sorted(ta - tb))}.")
    if tb - ta:
        L.append(f"**Tools in '{b}' but not '{a}':** {', '.join(sorted(tb - ta))}.")


def report_posting(R: dict, P: dict, code: str, occ, el, T, L: list, plan: dict | None = None,
                   progress: str | None = None, extras: dict | None = None):
    r = occ.set_index("onet_code").loc[code]
    post, p = P["posting"], R.get("person") or {}
    N = posting_compare(R, P, code, el)
    asks, usual = N[N.source == "posting"], N[N.source != "posting"]
    req = asks[~asks.preferred]
    L.append(f"# Posting check: {post.get('title') or 'job posting'}\n")
    L.append(f"Read as a **{r.title}** job ({code}). The posting twin = this posting's own asks, plus what this "
             f"kind of job usually needs that the posting doesn't mention.\n")
    L.append(f"**This posting asks for {len(asks)} things: you meet {int(asks.meets.sum())}"
             f" ({int(req.meets.sum())} of the {len(req)} required). Of {len(usual)} more things this kind of job "
             f"usually needs, you meet {int(usual.meets.sum())}.**\n")
    L.append(f"**Wish-list check:** {wish_list(R, P, N, occ, code)[1]}\n")
    if progress:
        L.append(progress + "\n")
    L.append("## 1. What this posting asks for\n")
    L.append("| Skill / knowledge | Posting asks (0-7) | Typical for the job | You | Gap | Posting says | Your resume shows |")
    L.append("|---|---|---|---|---|---|---|")
    for _, x in asks.iterrows():
        name = x.key + (" *(nice to have)*" if x.preferred else "")
        typ = f"{x.typical:.1f}" if x.typical == x.typical else "-"
        gap = "met" if x.meets else f"+{x.gap:.1f} to go"
        L.append(f"| {name} | {x.need:.1f} | {typ} | {x.you:.1f} | {gap} | {x.posting_evidence or '-'} | {x.resume or '-'} |")
    L.append("")
    L.append("## 2. What this kind of job usually needs (not in the posting)\n")
    L.append("Second priority: the employer didn't ask, but people in this job usually use these (importance 3+ of 5).\n")
    L.append("| Skill / knowledge | Typical (0-7) | You | Gap | Your resume shows |")
    L.append("|---|---|---|---|---|")
    for _, x in usual.iterrows():
        gap = "met" if x.meets else f"+{x.gap:.1f} to go"
        L.append(f"| {x.key} | {x.need:.1f} | {x.you:.1f} | {gap} | {x.resume or '-'} |")
    L.append("")
    L.append(f"## This posting vs a typical {r.title} job\n")
    A = N[N.source == "posting"]
    more = A[(A.asked - A.typical) >= 1.0].sort_values("asked", ascending=False)
    less = A[(A.asked - A.typical) <= -1.0]
    odd = A[(A.importance.isna() | (A.importance < RS.MATTERS)) & ~A.key.isin(more.key)]
    for _, x in more.iterrows():
        L.append(f"- **Asks more than usual: {x.key}** {x.asked:.1f} vs typical {x.typical:.1f} (\"{x.posting_evidence}\").")
    for _, x in less.iterrows():
        L.append(f"- Asks less than usual: {x.key} {x.asked:.1f} vs typical {x.typical:.1f}.")
    for _, x in odd.iterrows():
        imp = f"importance {x.importance:.1f} of 5" if x.importance == x.importance else "not rated for this job"
        L.append(f"- Unusual for this job: {x.key} ({imp}) (\"{x.posting_evidence}\").")
    if not (len(more) or len(less) or len(odd)):
        L.append("- Its skill asks are in line with the typical job.")
    req = post.get("required_education")
    if req in EDU_SHARE:
        share = EDU_SHARE[req](r)
        mine = p.get("highest_education")
        ok = mine in RS.EDU_ORDER and RS.EDU_ORDER.index(mine) >= RS.EDU_ORDER.index(req)
        ors = ors_degree_share(code, req)
        ors_txt = (f"; employers require at least that for {ors:.0%} of these jobs" if ors is not None else "")
        warn = (" - a higher bar than most of these jobs set" if ors is not None and ors < 0.5 else
                " - a higher bar than most people in the job meet" if ors is None and share < 0.5 else "")
        L.append(f"- **Degree:** requires {req}; {share:.0%} of people in this job have that level or more"
                 f"{ors_txt}{warn}. "
                 f"You: {mine or 'not found'} ({'meets it' if ok else 'below it'}).")
    elif req:
        L.append(f"- **Degree:** requires {req}.")
    yrs, mine_y = post.get("min_years_experience"), p.get("years_experience")
    if yrs:
        L.append(f"- **Experience:** asks {yrs:g}+ years; your resume shows {mine_y if mine_y is not None else '?'} "
                 "years in total (check whether the posting means years in this kind of work).")
    tools = post.get("tools") or []
    if tools:
        usual = RS.job_software(code)
        have = p.get("tools") or []
        L.append("- **Tools asked:** " + ", ".join(
            f"{t} ({'you have it' if tool_match(t, have) else 'not in your resume'}"
            f"{'' if tool_match(t, usual) else '; not usual for this job'})" for t in tools) + ".")
    L.append("")
    ats_section(R, P, L)
    improve_section(R, P, N, code, occ, el, L)
    if plan:
        plan_section(plan, L)
    if extras:
        extras_section(extras, L)
    people_section(R, r, occ, T, L, P)
    L.append("\n## How to read this\n")
    L.append("- *Posting* levels are Claude's reading of the posting, with the line it used; *typical* levels are "
             "the average for the job. A gap to the posting is what this employer wants; a gap to typical is what "
             "the job usually needs.")
    L.append("- \"Asks more than usual\" can mean a senior role, a stretch wish list, or a job title that hides a "
             "different job. Worth asking about in an interview.")


def load_postings(folder: Path, backend: str, model: str) -> list[tuple[str, dict]]:
    """Every posting in a folder. A posting with a .json of the same name next to it uses that (no AI); the rest are
    read by Claude once each and cached in data/me/resume/."""
    folder = folder.expanduser()
    if not folder.is_dir():
        sys.exit(f"No folder {folder}. Make it and put one posting per file in it (.txt .md .pdf .docx), e.g.\n"
                 f"  mkdir -p {folder} && pbpaste > {folder}/first_job.txt      # after copying a job ad")
    out = []
    for f in sorted(folder.iterdir()):
        if f.suffix.lower() not in DOC_TYPES:
            continue
        j = f.with_suffix(".json")
        text = RS.read_resume(f)
        if j.exists():
            P = RS.clean_posting(json.loads(j.read_text()), RS.elements())
        else:
            P = RS.rate_posting(text, backend, model, log=lambda m: print(f"  {f.name}: {m}"))
        P["_text"] = text
        out.append((f.stem, P))
    if not out:
        sys.exit(f"no postings (.txt .md .pdf .docx) in {folder}")
    return out


def rank_postings(R: dict, postings: list, occ, el):
    rows = []
    for name, P in postings:
        title = P["posting"].get("title") or name
        try:
            code, base = base_for_posting(P, title, occ, el, quiet=True)
        except SystemExit:
            code, base = None, None
        if code not in set(occ.onet_code):
            rows.append(dict(name=name, title=title, code=None, base=base or "?", score=-1.0, degree=None))
            continue
        N = posting_compare(R, P, code, el)
        asks, usual = N[N.source == "posting"], N[N.source != "posting"]
        req = asks[~asks.preferred]
        have = (R.get("person") or {}).get("tools") or []
        miss = [t for t in P["posting"].get("tools") or [] if not tool_match(t, have)]
        top = asks[~asks.meets & ~asks.preferred].head(1)
        top = top if len(top) else asks[~asks.meets].head(1)
        rows.append(dict(name=name, title=title, code=code, base=base, P=P, N=N, score=match_score(N),
                         wish=wish_list(R, P, N, occ, code)[0],
                         req=f"{int(req.meets.sum())}/{len(req)}", usual=f"{int(usual.meets.sum())}/{len(usual)}",
                         degree=degree_ok(R, P), tools_missing=miss,
                         gap=(f"{top.iloc[0].key} +{top.iloc[0].gap:.1f}" if len(top) else "none")))
    # a required degree you don't have goes below the rest, whatever the skills say
    rows.sort(key=lambda x: (x["degree"] is not False, x["score"]), reverse=True)
    return rows


def gaps_across(R: dict, rows: list, occ, el, L: list, k: int = 12):
    """Which gaps come up in many postings: closing one of those raises your match on several jobs at once."""
    done = [x for x in rows if x.get("code")]
    if len(done) < 2:
        return
    G = []
    for x in done:
        todo, _, _ = gap_kinds(R, x["N"], occ, el)
        for _, g in todo.iterrows():
            G.append(dict(key=g.key, posting=x["name"], gap=g.gap, kind=g.kind, asked=g.source == "posting"))
    n = len(done)
    L.append(f"## Gaps across your {n} postings (what to improve first)\n")
    L.append("A gap that shows up in many postings is worth more than one that shows up once. *Show it* = your "
             "current job usually covers it, so add a resume line; *Learn it* = a real gap.\n")
    if G:
        G = pd.DataFrame(G)
        A = G.groupby("key").agg(postings=("posting", "nunique"), asked=("asked", "sum"), gap=("gap", "mean"),
                                 show=("kind", lambda s: (s == "Show it").mean())).reset_index()
        A = A.sort_values(["postings", "asked", "gap"], ascending=[False, False, True]).head(k)
        L.append("| Gap | Postings with this gap | ...that the posting itself asks for | Avg shortfall (0-7) | Kind |")
        L.append("|---|---|---|---|---|")
        for _, a in A.iterrows():
            L.append(f"| {a.key} | {a.postings} of {n} | {int(a.asked)} | +{a.gap:.1f} | "
                     f"{'Show it' if a.show >= 0.5 else 'Learn it'} |")
    else:
        L.append("- No skill gaps in any of these postings.")
    tools = {}
    for x in done:
        for t in x.get("tools_missing") or []:
            tools.setdefault(t.lower(), [t, 0])[1] += 1
    deg = sum(1 for x in done if x.get("degree") is False)
    extra = [f"{t} ({c} of {n})" for t, c in sorted(tools.values(), key=lambda v: -v[1])]
    if extra:
        L.append(f"\n**Get it - tools named in postings but not in your resume:** {', '.join(extra)}.")
    if deg:
        L.append(f"**Get it - degree:** {deg} of {n} postings require a higher degree than your resume shows.")
    L.append("")


def report_rank(R: dict, rows: list, L: list, top: int, occ=None, el=None):
    p = R.get("person") or {}
    L.append("# Which postings match your digital-career twin best\n")
    L.append(f"You: {p.get('current_title') or '?'}; {p.get('highest_education') or '?'}; "
             f"{p.get('years_experience') or '?'} years. {len(rows)} postings compared.\n")
    L.append("**Wish-list check:** *apply anyway* = every required ask you miss is above what the job usually needs; "
             "*partly wish list* = some are; *real gaps* = they're at the usual level.\n")
    L.append("**Match** = share of each posting twin you already meet (the posting's own required asks count double, "
             "nice-to-haves half, what the job usually needs once). A required degree you don't have puts a posting "
             "below the rest.\n")
    L.append("| # | Posting | Read as | Match | Required asks met | Usual job needs met | Degree | Wish-list check | Tools you don't show | Biggest gap |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for i, x in enumerate(rows, 1):
        if x["code"] is None:
            L.append(f"| {i} | {x['title']} | {x['base']} (no skill ratings) | - | - | - | - | - | - | - |")
            continue
        deg = {None: "-", True: "ok", False: "**below**"}[x["degree"]]
        star = "**" if i <= top else ""
        L.append(f"| {i} | {star}{x['title']}{star} | {x['base']} | {star}{x['score']:.0%}{star} | {x['req']} | "
                 f"{x['usual']} | {deg} | {x['wish']} | {', '.join(x['tools_missing']) or '-'} | {x['gap']} |")
    L.append("")
    if occ is not None:
        gaps_across(R, rows, occ, el, L)
    L.append(f"Full reports for the top {top} are saved next to this file. Match ranks how ready your resume is "
             "today, not how good the job is for you: also look at pay, the step up, and what you want.")


def report_suggest(R: dict, occ, el, L: list, k: int = 12):
    S = occ.set_index("onet_code").join(RS.fit(R, el).rename("fit")).join(RS.closeness(R, el).rename("close"))
    p = R.get("person") or {}
    cur_wage, cur_name = None, p.get("current_title")
    if cur_name:
        try:
            ccode, ctitle = pick_job(cur_name)
            if ccode in S.index:
                cur_wage, cur_name = S.loc[ccode].wage_median, ctitle
        except SystemExit:
            pass

    def table(rows, title, note):
        L.append(f"## {title}\n")
        L.append(note + "\n")
        L.append("| Job | Closeness | Needs met | Median full-time wage | Growth to 2035 | Job zone | Typical education |")
        L.append("|---|---|---|---|---|---|---|")
        for code, x in rows.iterrows():
            edu = x.education_typical if isinstance(x.education_typical, str) else "-"
            B = bls()
            pr = B.projections(code) if B else None
            gr = f"{pr.growth_pct:+.1f}%" if pr is not None and pr.growth_pct == pr.growth_pct else "-"
            L.append(f"| {x.title} ({code}) | {x.close:.0%} | {x.fit:.0%} | {money(x.wage_median)} | {gr} | {int(x.job_zone)} | {edu} |")
        L.append("")

    L.append("# Resume check: closest jobs\n")
    if cur_wage is not None:
        L.append(f"Current job read as: {cur_name} (median full-time wage {money(cur_wage)}).\n")
    table(S.sort_values("close", ascending=False).head(k), "Most like your profile",
          "Closeness = how alike your skills and knowledge are to what each job needs (jobs that need far less "
          "than you have rank low too). Needs met = share of what the job really uses that you already show.")
    if cur_wage is not None and cur_wage == cur_wage:
        up = S[(S.fit >= 0.6) & (S.wage_median > cur_wage * 1.15)].sort_values(["fit", "close"], ascending=False)
        if len(up):
            table(up.head(k), "Step up: higher pay, most needs already met",
                  f"Jobs paying 15%+ more than your current job where you already show 60%+ of what they use.")
    L.append("Then run `--job` on any of them for the full gap list.")


def twin_path(name: str) -> Path:
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_") or "me"
    return TWINS / f"{name}.json"


def migrate_old_twin():
    if OLD_TWIN.exists() and not twin_path("me").exists():
        TWINS.mkdir(parents=True, exist_ok=True)
        twin_path("me").write_text(OLD_TWIN.read_text())
        print(f"(moved your twin to {twin_path('me').relative_to(ROOT)})")


def list_twins():
    files = sorted(TWINS.glob("*.json")) if TWINS.exists() else []
    if not files:
        print("No twins yet. Build one:  python resume_check.py my_resume.pdf --twin me")
        return
    print("Your digital-career twins (use with --twin NAME; 'me' is the default):")
    for f in files:
        if f.stem.endswith(".prev"):
            continue
        try:
            p = (json.loads(f.read_text()).get("person") or {})
        except ValueError:
            p = {}
        print(f"  {f.stem:16s} {p.get('current_title') or '?'}; {p.get('highest_education') or '?'}; "
              f"{p.get('years_experience') or '?'} years")


def save_twin(R: dict, name: str):
    f = twin_path(name)
    f.parent.mkdir(parents=True, exist_ok=True)
    note = ""
    if f.exists() and json.loads(f.read_text()) != R:
        f.with_suffix(".prev.json").write_text(f.read_text())
        note = f" (replaced; the old one is in {f.with_suffix('.prev.json').name})"
    f.write_text(json.dumps(R, indent=1))
    print(f"digital-career twin '{f.stem}' saved: {f.relative_to(ROOT)}{note}")


def what_if(R: dict, spec: str) -> dict:
    """'Programming=4, Mathematics=5, Tableau' -> a copy of the twin with those levels / tools (nothing saved)."""
    R = json.loads(json.dumps(R))
    keys = list(R["ratings"])
    for part in [x.strip() for x in spec.split(",") if x.strip()]:
        if "=" not in part:
            R["person"].setdefault("tools", []).append(part)
            print(f"(what-if: tool {part} added)")
            continue
        name, val = [x.strip() for x in part.split("=", 1)]
        hit = [k for k in keys if k.lower() == name.lower()] or \
              [k for k in keys if k.rsplit(" (", 1)[0].lower() == name.lower()]
        if not hit:
            sys.exit(f"--what-if: no item '{name}' (use names like 'Programming' or 'Mathematics (knowledge)')")
        for k in hit:
            print(f"(what-if: {k} {R['ratings'][k]['level']:.1f} -> {float(val):.1f})")
            R["ratings"][k]["level"] = max(0.0, min(7.0, float(val)))
    return R


FOOTER = ("---\n*Private: this report contains personal data from a resume. It was made on this computer and is saved "
          "only in output/resume_check/ (git-ignored); see PRIVACY.md to delete it.*\n\n"
          "*Data: this page includes information from the O*NET 30.3 Database by the U.S. Department of Labor, Employment "
          "and Training Administration (USDOL/ETA). Used under the CC BY 4.0 license. O*NET\u00ae is a trademark of "
          "USDOL/ETA. humanSim has modified all or some of this information. USDOL/ETA has not approved, endorsed, or "
          "tested these modifications. Adult skills data: OECD PIAAC Cycle 2 (2023), CC BY 4.0.*")


# ---------- delete personal data ----------

def forget(paths: list[Path], what: str, yes: bool = False):
    files = [f for p in paths if p.exists() for f in ([p] if p.is_file() else sorted(p.rglob("*"))) if f.is_file()]
    if not files:
        print(f"Nothing to delete for {what}.")
        return
    print(f"This permanently deletes {len(files)} file(s) for {what}:")
    for f in files[:12]:
        print("  " + str(f.relative_to(ROOT)))
    if len(files) > 12:
        print(f"  ... and {len(files) - 12} more")
    if not yes and input("Type 'delete' to confirm: ").strip().lower() != "delete":
        print("Cancelled; nothing deleted.")
        return
    for f in files:
        f.unlink()
    for p in paths:                                   # remove emptied folders
        if p.is_dir():
            for d in sorted([x for x in p.rglob("*") if x.is_dir()], reverse=True) + [p]:
                try:
                    d.rmdir()
                except OSError:
                    pass
    print(f"Deleted {len(files)} file(s).")


def save_report(L: list, name: str, show: bool = True) -> Path:
    f = OUT / f"{name}.md"
    f.write_text("\n".join(L) + "\n\n" + FOOTER + "\n")
    if show:
        print("\n" + "\n".join(L))
    print(f"\nsaved {f.relative_to(ROOT)}")
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("resume", nargs="?", help="resume file (.txt .md .pdf .docx); leave out to use your saved twin")
    ap.add_argument("--job", help="target job, e.g. 'statistician' (searched like careers_lookup.py)")
    ap.add_argument("--suggest", action="store_true", help="rank all jobs by fit")
    ap.add_argument("--ratings", help="reuse (or hand-edited) ratings JSON instead of rating again")
    ap.add_argument("--twin", default="me", help="which twin to use, or to save a rated resume as (default: me)")
    ap.add_argument("--twins", action="store_true", help="list your twins")
    ap.add_argument("--history", action="store_true", help="your twin's match with each posting over time")
    ap.add_argument("--forget-twin", metavar="NAME", help="delete one twin, its history and its reports")
    ap.add_argument("--forget-all", action="store_true",
                    help="delete all your career data: twins, history, cached resume/posting readings, reports")
    ap.add_argument("--compare-twin", help="compare --twin with another twin, e.g. 'linkedin' (what each undersells)")
    ap.add_argument("--save-twin", action="store_true", help="with --ratings: save those ratings as twin --twin")
    ap.add_argument("--posting", help="a job posting (.txt .md .pdf .docx): compare with it (the posting twin)")
    ap.add_argument("--posting-ratings", help="reuse (or hand-edited) posting JSON instead of reading it again")
    ap.add_argument("--postings", help="a folder of postings: rank them all by how well you match (a single file works too)")
    ap.add_argument("--plan", action="store_true",
                    help="with --posting / --postings: Claude turns the gaps into job-specific advice (1 call per posting, cached)")
    ap.add_argument("--letter", action="store_true", help="with --posting / --postings: Claude drafts a cover letter (cached)")
    ap.add_argument("--interview", action="store_true", help="with --posting / --postings: Claude writes likely questions + answers")
    ap.add_argument("--area", help="place for local pay (BLS OEWS): a metro like 'Seattle' or a state like WA")
    ap.add_argument("--what-if", help="try levels without saving, e.g. \"Programming=4, Tableau\" (a tool name adds the tool)")
    ap.add_argument("--top", type=int, default=3, help="with --postings: full reports for the top N (default 3)")
    ap.add_argument("--backend", default="anthropic", choices=["anthropic", "mock"])
    ap.add_argument("--model", default=RS.DEFAULT_MODEL)
    a = ap.parse_args()
    if not (RS.CAREERS / "occupations.parquet").exists():
        sys.exit("run python build_careers.py first")
    if a.forget_all:
        forget([TWINS, ROOT / "data/me/resume", OLD_TWIN, OUT], "all your career data")
        return
    if a.forget_twin:
        f = twin_path(a.forget_twin)
        forget([f, f.with_suffix(".prev.json"), history_path(a.forget_twin)] + sorted(OUT.glob(f"{f.stem}_*.md")),
               f"twin '{f.stem}'")
        print("Cached readings of the resume itself stay in data/me/resume/ until --forget-all.")
        return
    AREA["query"] = a.area
    migrate_old_twin()
    if a.twins:
        list_twins()
        return
    if a.history:
        show_history(a.twin)
        return
    if a.compare_twin:
        A_, B_ = twin_path(a.twin), twin_path(a.compare_twin)
        for f in (A_, B_):
            if not f.exists():
                list_twins()
                sys.exit(f"\nNo twin '{f.stem}'. Make it: python resume_check.py its_file.pdf --twin {f.stem}")
        L = []
        compare_twins(RS.clean(json.loads(A_.read_text()), RS.elements()),
                      RS.clean(json.loads(B_.read_text()), RS.elements()), A_.stem, B_.stem, L)
        OUT.mkdir(parents=True, exist_ok=True)
        save_report(L, f"compare_{A_.stem}_vs_{B_.stem}")
        return
    if a.ratings:
        R = RS.clean(json.loads(Path(a.ratings).read_text()), RS.elements())
        stem = Path(a.ratings).stem
    elif a.resume:
        R = RS.rate(RS.read_resume(Path(a.resume)), a.backend, a.model)
        stem = twin_path(a.twin).stem
        if a.backend != "mock":
            a.save_twin = True                     # a real rating of a resume is saved as twin --twin
    elif twin_path(a.twin).exists():
        R = RS.clean(json.loads(twin_path(a.twin).read_text()), RS.elements())
        stem = twin_path(a.twin).stem
        print(f"(using digital-career twin '{stem}')")
    else:
        if a.twin != "me":
            list_twins()
            sys.exit(f"\nNo twin '{a.twin}'. Make it:  python resume_check.py their_resume.pdf --twin {a.twin}")
        sys.exit("No twin yet. Build one from your resume:  python resume_check.py my_resume.pdf --suggest\n"
                 "or try the example:  python resume_check.py --ratings examples/ratings_teacher_example.json --suggest")
    if RS.rated_count(R) == 0:
        sys.exit("These ratings are all 0 (an empty reading, not real levels), so every gap would be wrong.\n"
                 "Rate the resume again:  python resume_check.py my_resume.pdf --suggest")
    if a.save_twin:
        save_twin(R, a.twin)
    track = not a.ratings and not a.what_if            # progress is kept for your saved twins only
    if a.what_if:
        R = what_if(R, a.what_if)
        stem += "_whatif"
    if a.postings and Path(a.postings).expanduser().is_file():
        a.posting, a.postings = str(Path(a.postings).expanduser()), None     # one posting: the full report
    if not (a.job or a.suggest or a.posting or a.posting_ratings or a.postings):
        if a.save_twin:
            return
        ap.print_help()
        sys.exit(1)
    occ, el, T = RS.load_twins()
    p = R.get("person") or {}
    print(f"\nResume read: {p.get('current_title') or '?'}; {p.get('highest_education') or '?'}"
          f"{' in ' + p['degree_field'] if p.get('degree_field') else ''}; "
          f"{p.get('years_experience') or '?'} years experience")
    OUT.mkdir(parents=True, exist_ok=True)
    if a.suggest:
        L = []
        report_suggest(R, occ, el, L)
        save_report(L, f"{stem}_suggest")
    if a.postings:
        rows = rank_postings(R, load_postings(Path(a.postings), a.backend, a.model), occ, el)
        L = []
        report_rank(R, rows, L, a.top, occ, el)
        save_report(L, f"{stem}_postings_rank")
        if track:
            for x in [x for x in rows if x["code"]]:
                log_progress(a.twin, x["name"], x["title"], x["score"], x["req"])
        for x in [x for x in rows if x["code"]][:a.top]:
            L = []
            plan = plan_for(R, x["P"], x["code"], occ, el, a.backend, a.model) if a.plan else None
            report_posting(R, x["P"], x["code"], occ, el, T, L, plan,
                           progress_line(a.twin, x["name"]) if track else None,
                           extras_for(R, x["P"], x["code"], occ, el, a))
            save_report(L, f"{stem}_vs_{x['name']}", show=False)
    if a.posting or a.posting_ratings:
        if a.posting_ratings:
            P = RS.clean_posting(json.loads(Path(a.posting_ratings).read_text()), RS.elements())
            pstem = Path(a.posting_ratings).stem
        elif Path(a.posting).with_suffix(".json").exists() and Path(a.posting).suffix != ".json":
            P = RS.clean_posting(json.loads(Path(a.posting).with_suffix(".json").read_text()), RS.elements())
            pstem = Path(a.posting).stem
            print(f"(using the ready-made reading {Path(a.posting).with_suffix('.json').name}, no AI)")
        else:
            P = RS.rate_posting(RS.read_resume(Path(a.posting)), a.backend, a.model)
            pstem = Path(a.posting).stem
        base = a.job or P["posting"].get("title") or ""
        if a.job:
            code, title = pick_job(base)
        else:
            code, title = base_for_posting(P, base, occ, el)
        if code not in set(occ.onet_code):
            sys.exit(f"The posting reads as '{title}', which has no O*NET skill ratings yet. Pick the closest rated job "
                     f"with --job (python careers_lookup.py '{title}' lists them).")
        print(f"\nPosting read as: {P['posting'].get('title')} -> base job {title} ({code})"
              + ("" if a.job else "  [override with --job]"))
        if a.posting and Path(a.posting).suffix != ".json":
            P["_text"] = RS.read_resume(Path(a.posting))
        prog = None
        if track:
            Np = posting_compare(R, P, code, el)
            rq = Np[(Np.source == "posting") & ~Np.preferred]
            log_progress(a.twin, pstem, P["posting"].get("title") or pstem, match_score(Np),
                         f"{int(rq.meets.sum())}/{len(rq)}")
            prog = progress_line(a.twin, pstem)
        L = []
        plan = plan_for(R, P, code, occ, el, a.backend, a.model) if a.plan else None
        report_posting(R, P, code, occ, el, T, L, plan, prog, extras_for(R, P, code, occ, el, a))
        save_report(L, f"{stem}_vs_{pstem}")
        a.job = None                                       # --job was only the base for the posting
    if a.job:
        code, title = pick_job(a.job)
        L = []
        report_job(R, code, occ, el, T, L)
        save_report(L, f"{stem}_{re.sub(r'[^a-z0-9]+', '_', title.lower()).strip('_')[:40]}")
    if (R.get("_meta") or {}).get("backend") == "mock" or ((a.posting or a.postings) and a.backend == "mock"):
        print("\nNOTE: --backend mock gives PRETEND ratings (word matching) to test the pipeline. Use Claude for real ones.")


if __name__ == "__main__":
    main()
