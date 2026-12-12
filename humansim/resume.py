"""Resume check: rate a person once on O*NET's scale, then compare them with any job twin.

1. Rate: Claude reads the resume and rates all 68 O*NET skills and knowledge areas (level 0-7), each with the resume
   line that shows it, using O*NET's own example tasks for levels (anchors) so "level 4" means the same as in O*NET.
   It also reads the highest degree, degree field, current job title and years of experience.
   The ratings are saved as an editable JSON file: fix any number and re-run without the AI.
2. Compare (no AI): for a target job, O*NET's needed level vs yours for every skill the job really uses, then what
   real people in jobs like it look like (Census ACS: degrees, wages; PIAAC: tested skills and how heavily the job
   uses them) and real moves into it (CPS).
3. Suggest (no AI): rank all 894 job twins by how much of what each job needs you already show.

The resume never leaves your machine except to be read by Claude (Anthropic API); nothing is stored elsewhere.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import time
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CAREERS = ROOT / "data/populace/careers"
DOMAINS = {"essential_skill": "skill", "transferable_skill": "skill", "knowledge": "knowledge"}
ID_PREFIX = {"skill": ("2.A", "2.B"), "knowledge": ("2.C",)}
MATTERS = 3.0                   # importance at or above this = the job really uses it
MEETS = 0.5                     # within half a level counts as meeting the need
EDU_ORDER = ["Less than high school", "High school", "Some college", "Associate's", "Bachelor's", "Master's",
             "Professional degree", "Doctorate"]
PROMPT_VERSION = "resume-v3"          # v3: tolerant parsing; v2 cache entries may hold all-zero ratings
DEFAULT_MODEL = "claude-sonnet-5-5"


def key_of(domain: str, element: str) -> str:
    """'Mathematics (skill)' vs 'Mathematics (knowledge)': O*NET has both."""
    return f"{element} ({DOMAINS[domain]})"


# ---------------------------------------------------------------- elements and anchors
def elements() -> pd.DataFrame:
    """The 68 skills and knowledge areas, with O*NET's example tasks at each level."""
    el = pd.read_parquet(CAREERS / "elements.parquet")
    el = el[el.domain.isin(DOMAINS)]
    names = el[["domain", "element"]].drop_duplicates().reset_index(drop=True)
    names["key"] = [key_of(d, e) for d, e in zip(names.domain, names.element)]
    z = zipfile.ZipFile(ROOT / "data/raw/onet/db_30_3_text.zip")
    root = z.namelist()[0].split("/")[0]
    a = pd.read_csv(z.open(f"{root}/Level Scale Anchors.txt"), sep="\t", quoting=csv.QUOTE_NONE)
    a = a[a["Scale ID"] == "LV"]
    anchors = {}
    for (eid, name), g in a.groupby(["Element ID", "Element Name"]):
        kind = "knowledge" if str(eid).startswith("2.C") else "skill"
        anchors[f"{name} ({kind})"] = "; ".join(f"{int(v)} = {t}" for v, t in zip(g["Anchor Value"], g["Anchor Description"]))
    names["anchors"] = names.key.map(anchors).fillna("")
    return names


# ---------------------------------------------------------------- reading a resume file
def read_resume(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            raise SystemExit("pip install pypdf (to read PDF resumes), or save the resume as .txt")
        return "\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
    if ext == ".docx":
        try:
            import docx
        except ImportError:
            raise SystemExit("pip install python-docx (to read Word resumes), or save the resume as .txt")
        return "\n".join(p.text for p in docx.Document(str(path)).paragraphs)
    return path.read_text(errors="replace")


# ---------------------------------------------------------------- rating
SYSTEM = """You rate a person's resume on the O*NET scale for skills and knowledge, for a careers tool.
For each item, give the LEVEL (0-7) the resume shows the person has actually used or reached, using O*NET's own
example tasks for that item (anchors) so your numbers mean what O*NET's mean. 0 = no sign at all.
Rules:
- Rate only what the resume shows (jobs, tasks, projects, degrees, certificates). Titles alone are weak evidence.
- Evidence: a short quote or close paraphrase from the resume (under 20 words). Empty if none.
- Do not reward buzzwords: a listed tool with no use described is at most level 2.
- Be consistent: a typical full-time worker in a job that needs an item at level 4 shows about level 4.
Also read: highest_education (one of: Less than high school, High school, Some college, Associate's, Bachelor's,
Master's, Professional degree, Doctorate), degree_field, current_title (most recent job title), years_experience,
tools (software, languages, platforms and equipment the resume names).
Reply with JSON only:
{"person": {"highest_education": str, "degree_field": str|null, "current_title": str|null, "years_experience": number|null,
            "tools": [str]},
 "ratings": {"<item>": {"level": number, "evidence": str}, ...}}   (every item listed, exact names)

ITEMS (name: O*NET example tasks by level)
"""


def _cache_path() -> Path:
    p = ROOT / "data/me/resume"
    p.mkdir(parents=True, exist_ok=True)
    return p


def rate(text: str, backend: str = "anthropic", model: str = DEFAULT_MODEL, log=print) -> dict:
    E = elements()
    items = "\n".join(f"- {k}: {a}" for k, a in zip(E.key, E.anchors))
    h = hashlib.sha256(f"{PROMPT_VERSION}|{backend}|{model}|{text}".encode()).hexdigest()[:16]
    out = _cache_path() / f"ratings_{h}.json"
    if out.exists():
        log(f"(ratings from {out.relative_to(ROOT)}, no AI call)")
        R = json.loads(out.read_text())
        R.setdefault("resume_text", text[:30000])
        return R
    if backend == "mock":
        R = mock_rate(text, E)
    else:
        try:
            import anthropic
        except ImportError:
            raise SystemExit("pip install anthropic (or use --backend mock to test, or --ratings FILE)")
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise SystemExit("ANTHROPIC_API_KEY not set (or use --backend mock to test, or --ratings FILE)")
        client = anthropic.Anthropic()
        log(f"asking {model} to rate the resume on {len(E)} O*NET items ...")
        t0 = time.time()
        msg = client.messages.create(
            model=model, max_tokens=8000,
            system=[{"type": "text", "text": SYSTEM + items, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": "RESUME:\n\n" + text[:30000]}])
        raw = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        (_cache_path() / f"ratings_{h}.raw.txt").write_text(raw)          # Claude's reply as sent, for checking
        R = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
        log(f"  done in {time.time() - t0:.0f}s ({msg.usage.input_tokens:,} in / {msg.usage.output_tokens:,} out tokens)")
    R = clean(R, E)
    if rated_count(R) == 0:
        raise SystemExit("The reply had no usable skill ratings (all 0), so nothing was saved. Claude's reply is in "
                         f"data/me/resume/ratings_{h}.raw.txt; please send it so the reader can be fixed.")
    R["_meta"] = dict(backend=backend, model=model if backend != "mock" else "-", prompt=PROMPT_VERSION,
                      note="Edit any level (0-7) and re-run with --ratings this_file.json")
    R["resume_text"] = text[:30000]          # kept on your computer only, so --plan can quote your own lines
    out.write_text(json.dumps(R, indent=1))
    log(f"ratings saved to {out.relative_to(ROOT)} (edit and re-run with --ratings)")
    return R


def _flat_ratings(r) -> dict:
    """Ratings as {name: {level, evidence}}, whatever shape the reply used: nested by type
    ({"skills": {...}, "knowledge": {...}}), a list of {"item"/"name", "level"} rows, or bare numbers."""
    out = {}
    if isinstance(r, list):
        for x in r:
            if isinstance(x, dict):
                name = x.get("item") or x.get("name") or x.get("element")
                if name:
                    out[str(name)] = x
        return out
    for k, v in (r or {}).items():
        if isinstance(v, dict) and v and all(isinstance(x, (dict, int, float)) for x in v.values()) \
                and "level" not in v:
            kind = "knowledge" if "knowledge" in k.lower() else "skill" if "skill" in k.lower() else None
            for k2, v2 in v.items():
                out[f"{k2} ({kind})" if kind and "(" not in k2 else k2] = v2
        else:
            out[k] = v
    return out


def _norm(k: str) -> str:
    return re.sub(r"[^a-z ]", "", k.lower().replace("&", "and")).strip()


def clean(R: dict, E: pd.DataFrame) -> dict:
    r = _flat_ratings(R.get("ratings"))
    tag = re.compile(r"\s*\((skill|knowledge)s?\)\s*$", re.I)
    exact = {_norm(tag.sub(lambda m: f" ({m.group(1)})", k)): v for k, v in r.items()}   # "mathematics knowledge"
    bare = {_norm(k): v for k, v in r.items() if not tag.search(k)}            # untagged "Mathematics": both kinds
    out = {}
    for k in E.key:
        name = k.rsplit(" (", 1)[0]
        v = exact.get(_norm(k)) or bare.get(_norm(name)) or {}                   # "Mathematics" fits both kinds
        if isinstance(v, (int, float)):
            v = {"level": v}
        try:
            lv = float(v.get("level", 0)) if isinstance(v, dict) else 0.0
        except (TypeError, ValueError):
            lv = 0.0
        ev = v.get("evidence") if isinstance(v, dict) else ""
        out[k] = dict(level=max(0.0, min(7.0, lv)), evidence=str(ev or "")[:200])
    person = R.get("person") or {}
    if person.get("highest_education") not in EDU_ORDER:
        person["highest_education"] = None
    person["tools"] = [str(t) for t in (person.get("tools") or [])][:60]
    return dict(person=person, ratings=out)


def rated_count(R: dict) -> int:
    """How many items have a level above 0 (a real resume shows at least a dozen)."""
    return sum(1 for v in (R.get("ratings") or {}).values() if v.get("level", 0) > 0)


def mock_rate(text: str, E: pd.DataFrame) -> dict:
    """Pretend ratings for testing the pipeline: words of the item found in the resume -> a level. Not a real rating."""
    t = text.lower()
    r = {}
    for k in E.key:
        words = [w for w in re.findall(r"[a-z]+", k.split(" (")[0].lower()) if len(w) > 3 and w not in ("and", "with")]
        hits = sum(t.count(w) for w in words)
        line = next((ln.strip() for ln in text.splitlines() if any(w in ln.lower() for w in words)), "")
        r[k] = dict(level=min(6, 1 + 1.5 * hits) if hits else 0.5, evidence=line[:120])
    edu = next((e for e in reversed(EDU_ORDER) if e.lower().split("'")[0].split()[0] in t), None)
    return dict(person=dict(highest_education=edu, degree_field=None, current_title=None, years_experience=None,
                            tools=mock_tools(text)), ratings=r)


def mock_tools(text: str) -> list[str]:
    """Pretend tool extraction: names from O*NET's software lists that appear in the text."""
    occ = pd.read_parquet(CAREERS / "occupations.parquet")
    names = set()
    for col in ("in_demand_software", "hot_software"):
        for v in occ[col].dropna():
            names.update(v)
    t = text.lower()
    return sorted(n for n in names if len(n) > 2 and re.search(r"\b" + re.escape(n.lower()) + r"\b", t))[:40]


# ---------------------------------------------------------------- reading a job posting
POSTING_SYSTEM = """You read ONE job posting for a careers tool and say what level of each O*NET skill or knowledge
area the job asks for, on O*NET's 0-7 scale, using O*NET's example tasks for levels (anchors).
Rules:
- Include only items the posting asks for, explicitly or clearly through the duties. Omit everything else.
- For each, the level the duties need (not the most impressive reading), and the posting line (under 20 words).
- "Nice to have" items: include with "preferred": true.
Also read: title, required_education and preferred_education (each one of: Less than high school, High school,
Some college, Associate's, Bachelor's, Master's, Professional degree, Doctorate, or null), min_years_experience
(number or null), tools (software, languages, platforms, equipment named).
Reply with JSON only:
{"posting": {"title": str, "required_education": str|null, "preferred_education": str|null,
             "min_years_experience": number|null, "tools": [str]},
 "asks": {"<item>": {"level": number, "evidence": str, "preferred": bool}, ...}}   (exact item names)

ITEMS (name: O*NET example tasks by level)
"""


def rate_posting(text: str, backend: str = "anthropic", model: str = DEFAULT_MODEL, log=print) -> dict:
    E = elements()
    items = "\n".join(f"- {k}: {a}" for k, a in zip(E.key, E.anchors))
    h = hashlib.sha256(f"posting-v1|{backend}|{model}|{text}".encode()).hexdigest()[:16]
    out = _cache_path() / f"posting_{h}.json"
    if out.exists():
        log(f"(posting read from {out.relative_to(ROOT)}, no AI call)")
        return json.loads(out.read_text())
    if backend == "mock":
        P = mock_posting(text, E)
    else:
        import anthropic
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise SystemExit("ANTHROPIC_API_KEY not set (or use --backend mock to test, or --posting-ratings FILE)")
        log(f"asking {model} to read the posting ...")
        msg = anthropic.Anthropic().messages.create(
            model=model, max_tokens=4000,
            system=[{"type": "text", "text": POSTING_SYSTEM + items, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": "JOB POSTING:\n\n" + text[:20000]}])
        raw = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        P = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
    P = clean_posting(P, E)
    P["_meta"] = dict(backend=backend, model=model if backend != "mock" else "-",
                      note="Edit any level (0-7), add or remove items, and re-run with --posting-ratings this_file.json")
    out.write_text(json.dumps(P, indent=1))
    log(f"posting saved to {out.relative_to(ROOT)} (edit and re-run with --posting-ratings)")
    return P


def clean_posting(P: dict, E: pd.DataFrame) -> dict:
    keys = {k.lower(): k for k in E.key}
    asks = {}
    for k, v in (P.get("asks") or {}).items():
        kk = keys.get(str(k).lower())
        if not kk or not isinstance(v, dict):
            continue
        try:
            lv = max(0.0, min(7.0, float(v.get("level", 0))))
        except (TypeError, ValueError):
            continue
        asks[kk] = dict(level=lv, evidence=str(v.get("evidence") or "")[:200], preferred=bool(v.get("preferred")))
    post = P.get("posting") or {}
    for f in ("required_education", "preferred_education"):
        if post.get(f) not in EDU_ORDER:
            post[f] = None
    try:
        post["min_years_experience"] = float(post["min_years_experience"]) if post.get("min_years_experience") is not None else None
    except (TypeError, ValueError):
        post["min_years_experience"] = None
    post["tools"] = [str(t) for t in (post.get("tools") or [])][:60]
    return dict(posting=post, asks=asks)


def mock_posting(text: str, E: pd.DataFrame) -> dict:
    """Pretend posting reading for testing: items whose words appear -> level 4. Not a real reading."""
    t = text.lower()
    asks = {}
    for k in E.key:
        words = [w for w in re.findall(r"[a-z]+", k.split(" (")[0].lower()) if len(w) > 3]
        line = next((ln.strip() for ln in text.splitlines() if any(w in ln.lower() for w in words)), "")
        if line:
            asks[k] = dict(level=4.0, evidence=line[:120], preferred="preferred" in line.lower())
    yrs = re.search(r"(\d+)\+?\s*years", t)
    req = next((e for e in reversed(EDU_ORDER) if e.lower().split("'")[0].split()[0] in t), None)
    first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    return dict(posting=dict(title=first[:80], required_education=req, preferred_education=None,
                             min_years_experience=float(yrs.group(1)) if yrs else None, tools=mock_tools(text)),
                asks=asks)


_SOFTWARE = None


def job_software(code: str) -> list[str]:
    """Every software / technology O*NET lists for a job (often 100+), not just the shortlists in the twins."""
    global _SOFTWARE
    if _SOFTWARE is None:
        z = zipfile.ZipFile(ROOT / "data/raw/onet/db_30_3_text.zip")
        root = z.namelist()[0].split("/")[0]
        sw = pd.read_csv(z.open(f"{root}/Software Skills.txt"), sep="\t", quoting=csv.QUOTE_NONE)
        _SOFTWARE = sw.groupby("O*NET-SOC Code")["Workplace Example"].apply(list).to_dict()
    return _SOFTWARE.get(code, [])


_VOCAB = None
VENDORS = ("Microsoft", "Adobe", "Oracle", "IBM", "Google", "Apple", "Amazon", "SAP", "Autodesk", "Atlassian",
           "Salesforce", "Cisco", "VMware", "Intuit", "Tableau Software", "The MathWorks", "Apache", "Red Hat")


def software_vocab() -> set[str]:
    """Every software / technology name O*NET lists for any job, plus short forms ('Microsoft Excel' -> 'Excel')."""
    global _VOCAB
    if _VOCAB is None:
        job_software("")                                # loads _SOFTWARE
        names = {n for v in _SOFTWARE.values() for n in v if isinstance(n, str)}
        out = set()
        for n in names:
            n = re.sub(r"\s*\(.*?\)", "", n).strip()
            if len(n) < 2:
                continue
            out.add(n)
            for v in VENDORS:
                if n.startswith(v + " ") and len(n) > len(v) + 2:
                    out.add(n[len(v) + 1:])
        generic = {"e-mail", "email", "internet", "web", "spreadsheet", "word", "software", "data", "cloud", "database",
                   "analytics", "reports", "report", "project", "calendar", "mail", "video", "office", "scheduling",
                   "access", "teams", "outlook express", "notes", "chat", "browser", "search", "photos", "maps",
                   "forms", "sheets", "slides", "docs", "drive", "time", "go", "r"}
        _VOCAB = {n for n in out if n.lower() not in generic}
    return _VOCAB


def posting_needs(P: dict, code: str, el: pd.DataFrame) -> pd.DataFrame:
    """The posting twin: the job's usual needs (O*NET, importance 3+), with the posting's own asks on top."""
    e = el[el.onet_code == code].set_index("key")
    rows = []
    for k in set(e.index[e.importance >= MATTERS]) | set(P["asks"]):
        typical = float(e.level.get(k, float("nan"))) if k in e.index else float("nan")
        imp = float(e.importance.get(k, float("nan"))) if k in e.index else float("nan")
        a = P["asks"].get(k)
        rows.append(dict(key=k, typical=typical, importance=imp, asked=a["level"] if a else float("nan"),
                         need=a["level"] if a else typical, source="posting" if a else "typical for the job",
                         posting_evidence=a["evidence"] if a else "", preferred=a["preferred"] if a else False))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- comparing with job twins
def load_twins():
    occ = pd.read_parquet(CAREERS / "occupations.parquet")
    el = pd.read_parquet(CAREERS / "elements.parquet")
    el = el[el.domain.isin(DOMAINS)].copy()
    el["key"] = [key_of(d, e) for d, e in zip(el.domain, el.element)]
    T = pd.read_parquet(CAREERS / "transitions.parquet") if (CAREERS / "transitions.parquet").exists() else pd.DataFrame()
    return occ, el, T


def gaps(R: dict, code: str, el: pd.DataFrame) -> pd.DataFrame:
    e = el[(el.onet_code == code) & (el.importance >= MATTERS)].copy()
    e["you"] = e.key.map(lambda k: R["ratings"].get(k, {}).get("level", 0.0))
    e["evidence"] = e.key.map(lambda k: R["ratings"].get(k, {}).get("evidence", ""))
    e["gap"] = (e.level - e.you).round(1)
    e["meets"] = e.gap <= MEETS
    return e.sort_values(["meets", "gap", "importance"], ascending=[True, False, False])


def fit(R: dict, el: pd.DataFrame) -> pd.Series:
    """Per job: importance-weighted share of the job's needs (importance 3+) you meet."""
    e = el[el.importance >= MATTERS].copy()
    e["you"] = e.key.map(lambda k: R["ratings"].get(k, {}).get("level", 0.0))
    e["ok"] = (e.level - e.you) <= MEETS
    return e.groupby("onet_code").apply(lambda g: (g.importance * g.ok).sum() / g.importance.sum(), include_groups=False)


def closeness(R: dict, el: pd.DataFrame) -> pd.Series:
    """Per job: how alike your whole profile is to what the job needs (1 = identical). Every item counts, weighted
    by how important it is to the job, so jobs needing far LESS than you have rank low too (over-qualified)."""
    e = el.copy()
    e["you"] = e.key.map(lambda k: R["ratings"].get(k, {}).get("level", 0.0))
    e["d"] = (e.level - e.you).abs() / 7
    return e.groupby("onet_code").apply(lambda g: 1 - (g.importance * g.d).sum() / g.importance.sum(),
                                        include_groups=False)


def heavy(share) -> str:
    if share != share:
        return "?"
    return "heavily" if share >= 0.6 else "often" if share >= 0.4 else "less often"


def edu_band(e: str | None) -> str | None:
    if not e:
        return None
    i = EDU_ORDER.index(e)
    return "graduate" if i >= 5 else "bachelor's" if i == 4 else "less than bachelor's"


# ---------------------------------------------------------------------------------------------------------------
# --plan: Claude turns the gap lists into job-specific advice, using only facts already in the resume

PLAN_VERSION = "plan-v2"
PLAN_SYSTEM = """You help one person improve their resume for ONE job posting, for a careers tool.
You get: the resume (or, if the full text is missing, the resume lines it was rated from), the job posting, and a gap
analysis already computed from O*NET (levels 0-7):
- SHOW IT: skills the person's current job usually involves at the needed level, but the resume doesn't show well.
- LEARN IT: real gaps, most important first.
- GET IT: tools the posting names that the resume doesn't.
Your job is to make each item concrete for THIS posting.

HONESTY RULES (most important):
- Never invent experience, employers, titles, numbers, tools, degrees or results. Every resume line you suggest must
  rest on something the resume already says; quote that part exactly in "based_on".
- If nothing in the resume supports a SHOW IT item, do not write a line for it: move it to "learn_it" instead.
- Tools the resume doesn't mention go in "keywords" with "only_if": the person adds them only if they truly used them.
- Keep the person's real seniority; don't inflate or shrink it.
- Don't name O*NET or any other data source in your text; say "level 5 of 7" instead.

Reply with ONE JSON object, nothing else:
{
 "summary": "2-3 sentence resume summary aimed at this posting, using only facts from the resume",
 "show_it": [{"item": "<exact item name>", "resume_line": "<a new or rewritten bullet>",
              "based_on": "<exact words from the resume it rests on>"}],
 "learn_it": [{"item": "<exact item name>",
               "target": "<what the needed level means for THIS posting, in one sentence>",
               "how": "<2-3 concrete steps>",
               "then_add": "<the resume line to add once done>"}],
 "keywords": [{"term": "<word from the posting>", "where": "<skills / a bullet / summary>",
               "only_if": "<the condition under which it's honest to add>"}],
 "project": {"title": "...", "covers": ["<items and tools it closes>"], "steps": ["...", "..."],
             "resume_line_after": "<line to add when finished>"},
 "interview": ["<one likely question about the biggest gap, with how to answer honestly>"]
}
Keep it short: at most 5 show_it, 5 learn_it, 8 keywords, 1 project, 3 interview items."""


def make_plan(resume_text: str, posting_text: str, gaps: dict, backend: str = "anthropic",
              model: str = DEFAULT_MODEL, log=print) -> dict:
    """One Claude call per (resume, posting, gaps); cached in data/me/resume/plan_<hash>.json."""
    payload = json.dumps(gaps, sort_keys=True)
    h = hashlib.sha256(f"{PLAN_VERSION}|{backend}|{model}|{resume_text}|{posting_text}|{payload}".encode()).hexdigest()[:16]
    out = _cache_path() / f"plan_{h}.json"
    if out.exists():
        log(f"(plan from {out.relative_to(ROOT)}, no AI call)")
        return json.loads(out.read_text())
    if backend == "mock":
        plan = mock_plan(gaps)
    else:
        try:
            import anthropic
        except ImportError:
            raise SystemExit("pip install anthropic (or use --backend mock to test)")
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise SystemExit("ANTHROPIC_API_KEY not set (or use --backend mock to test)")
        log(f"asking {model} for a plan for this posting ...")
        t0 = time.time()
        msg = anthropic.Anthropic().messages.create(
            model=model, max_tokens=4000,
            system=[{"type": "text", "text": PLAN_SYSTEM, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content":
                       f"RESUME:\n\n{resume_text[:30000]}\n\nJOB POSTING:\n\n{posting_text[:20000]}\n\n"
                       f"GAP ANALYSIS (computed, O*NET 0-7):\n{json.dumps(gaps, indent=1)}"}])
        raw = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        (_cache_path() / f"plan_{h}.raw.txt").write_text(raw)
        plan = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
        log(f"  done in {time.time() - t0:.0f}s ({msg.usage.input_tokens:,} in / {msg.usage.output_tokens:,} out tokens)")
    plan = check_plan(plan, resume_text)
    plan["_meta"] = dict(backend=backend, model=model if backend != "mock" else "-", prompt=PLAN_VERSION)
    out.write_text(json.dumps(plan, indent=1))
    return plan


def _words(t: str) -> list[str]:
    return re.findall(r"[a-z0-9+#.%$]+", (t or "").lower())


def check_plan(plan: dict, resume_text: str) -> dict:
    """Honesty check: each suggested line must quote the resume. A quote we can't find is flagged, not hidden."""
    res = " ".join(_words(resume_text))
    for x in plan.get("show_it") or []:
        q = " ".join(_words(x.get("based_on", "")))
        x["grounded"] = bool(q) and (q in res or _overlap(q, res) >= 0.8)
    return plan


def _overlap(q: str, res: str) -> float:
    qs = q.split()
    if not qs:
        return 0.0
    rs = set(res.split())
    return sum(1 for w in qs if w in rs) / len(qs)


def mock_plan(gaps: dict) -> dict:
    """PRETEND plan for testing the pipeline without an API key."""
    ev = gaps.get("resume_lines") or [""]
    return {
        "summary": "(mock) A summary aimed at this posting would go here.",
        "show_it": [{"item": g["item"], "resume_line": f"(mock) A bullet showing {g['item']}.", "based_on": ev[0]}
                    for g in gaps.get("show_it", [])[:3]],
        "learn_it": [{"item": g["item"], "target": f"(mock) What level {g['need']} means for this posting.",
                      "how": "(mock) steps", "then_add": "(mock) line"} for g in gaps.get("learn_it", [])[:3]],
        "keywords": [{"term": t, "where": "skills", "only_if": "you have used it"} for t in gaps.get("tools_missing", [])],
        "project": {"title": "(mock) project", "covers": [g["item"] for g in gaps.get("learn_it", [])[:2]],
                    "steps": ["(mock) step 1", "(mock) step 2"], "resume_line_after": "(mock) line"},
        "interview": ["(mock) question"],
    }


# ---------------------------------------------------------------------------------------------------------------
# --letter and --interview: same pattern as --plan (one cached Claude call, every claim quotes the resume)

EXTRA_VERSION = "extra-v2"
LETTER_SYSTEM = """You write a short cover letter (180-250 words) for ONE person and ONE job posting, for a careers tool.
You get the resume, the posting, and a computed analysis: where the person exceeds what the posting or job needs
(strengths), real gaps, and a wish-list check (whether the gaps are above what the job usually needs).
Rules: never invent experience, employers, titles, numbers or tools. Lead with the 2-3 strengths that matter most to
THIS posting, with concrete facts from the resume. Don't apologize for gaps; if a real gap is central, you may say in
one sentence what the person is doing about it only if the resume shows it. Plain, confident, no cliches.
Don't name O*NET or any other data source in your text.
Reply with ONE JSON object: {"letter": "<the letter, with \\n between paragraphs>",
 "claims": [{"sentence": "<a sentence of the letter stating a fact about the person>",
             "based_on": "<exact words from the resume it rests on>"}]}"""
INTERVIEW_SYSTEM = """You prepare ONE person for an interview for ONE job posting, for a careers tool.
You get the resume, the posting, and a computed analysis (strengths, real gaps, items the posting asks more of than
the job usually needs). Write 6 likely questions: 3 about the gaps or the asks-more-than-usual items, 2 that let the
person show strengths, 1 behavioral. For each, an honest answer outline using only facts from the resume (STAR form
where it fits). Never invent experience; for a real gap, the honest answer says what they know and how they'd close it.
Don't name O*NET or any other data source in your text.
Reply with ONE JSON object: {"questions": [{"question": "...", "why_they_ask": "<one line>",
 "answer_outline": "<2-4 short lines>", "based_on": "<exact words from the resume the answer uses, or empty>"}]}"""


def make_extra(kind: str, resume_text: str, posting_text: str, ctx: dict, backend: str = "anthropic",
               model: str = DEFAULT_MODEL, log=print) -> dict:
    system = {"letter": LETTER_SYSTEM, "interview": INTERVIEW_SYSTEM}[kind]
    payload = json.dumps(ctx, sort_keys=True)
    h = hashlib.sha256(f"{EXTRA_VERSION}|{kind}|{backend}|{model}|{resume_text}|{posting_text}|{payload}".encode()
                       ).hexdigest()[:16]
    out = _cache_path() / f"{kind}_{h}.json"
    if out.exists():
        log(f"({kind} from {out.relative_to(ROOT)}, no AI call)")
        return json.loads(out.read_text())
    if backend == "mock":
        ev = (ctx.get("resume_lines") or [""])[0]
        res = ({"letter": "(mock) Dear hiring team,\n(mock) paragraph about strengths.\n(mock) Sincerely",
                "claims": [{"sentence": "(mock) claim", "based_on": ev}]} if kind == "letter" else
               {"questions": [{"question": f"(mock) Tell me about {g['item']}.", "why_they_ask": "(mock)",
                               "answer_outline": "(mock)", "based_on": ev} for g in ctx.get("learn_it", [])[:3]]})
    else:
        try:
            import anthropic
        except ImportError:
            raise SystemExit("pip install anthropic (or use --backend mock to test)")
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise SystemExit("ANTHROPIC_API_KEY not set (or use --backend mock to test)")
        log(f"asking {model} for the {kind} ...")
        msg = anthropic.Anthropic().messages.create(
            model=model, max_tokens=3000,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content":
                       f"RESUME:\n\n{resume_text[:30000]}\n\nJOB POSTING:\n\n{posting_text[:20000]}\n\n"
                       f"ANALYSIS (computed, O*NET 0-7):\n{json.dumps(ctx, indent=1)}"}])
        raw = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        (_cache_path() / f"{kind}_{h}.raw.txt").write_text(raw)
        res = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
    res_words = " ".join(_words(resume_text))
    for x in (res.get("claims") or []) + (res.get("questions") or []):
        q = " ".join(_words(x.get("based_on", "")))
        x["grounded"] = (not q and kind == "interview") or (bool(q) and (q in res_words or _overlap(q, res_words) >= 0.8))
    res["_meta"] = dict(backend=backend, model=model if backend != "mock" else "-", prompt=EXTRA_VERSION)
    out.write_text(json.dumps(res, indent=1))
    return res
