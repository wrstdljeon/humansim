"""Survey mode: answer any survey question with "tape on the wall".

For each new question:
  1. PLAN    the AI looks at the question and at what humansim already knows about people
             (persona attributes, persona subdomains, behavior-history features) and says
             - which existing attributes matter,
             - which new ones are needed, and whether each is GENERIC (added to the main
               persona file, persona_schema.generated.yaml, or profile_features.yaml) or
               NARROW (saved to a subdomain file the AI can pick again for later questions).
  2. FILL    new persona attributes are sampled for everyone, conditioned on what we already
             know about them; history features are computed from what they did in the simulation.
  3. GROUP   people are sorted into a few hundred groups by the 3-5 traits that matter.
  4. ASK     the AI is asked once per group: "out of 100 people like this, how many give each
             answer?" Answers are saved (cache/survey_tape.json): the tape on the wall.
  5. SPREAD  everyone draws an answer from their group's spread, plus a little personal taste.
  6. REPORT  totals and segments with ranges; optionally compared with a small REAL survey.

Backends: mock (free, rule-based pretend AI, for testing) or anthropic (Claude).
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from .catalog import ConfigError, load_yaml

PROMPT_VERSION = "s2"
PRICES = {"haiku": (1.0, 5.0), "sonnet": (3.0, 15.0), "opus": (5.0, 25.0)}
FEATURE_KINDS = {
    "action_per_week": "how many times per week the person did one action in the simulation (needs `action`)",
    "category_minutes_per_day": "average minutes per day in one activity category (needs `category`)",
}
ID_RE = re.compile(r"^[a-z][a-z0-9_]{2,40}$")


# ------------------------------------------------------------------ small io helpers
def read_yaml(path: Path, default):
    return (load_yaml(path) or default) if path.exists() else default


def write_yaml(path: Path, data, header: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header.rstrip() + "\n\n" + yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=110))


def qhash(*parts) -> str:
    return hashlib.sha1(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


def json_from_text(t: str):
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j < 0:
        raise ValueError("no JSON object in model output")
    return json.loads(t[i:j + 1])


# ------------------------------------------------------------------ knowledge store
class Knowledge:
    """Everything humansim knows how to describe people with, and where each piece lives."""

    GEN_HEADER = """# =====================================================================
# GENERIC persona attributes added by the survey planner (AI). Loaded with
# persona_schema.yaml every time, so they are part of the main persona.
# Machine-written: review, edit or delete entries freely.
# ====================================================================="""
    SUB_HEADER = """# =====================================================================
# Persona SUBDOMAIN added by the survey planner (AI): attributes too narrow for
# the main persona. The planner can select this subdomain again for later
# questions. Machine-written: review, edit or delete freely.
# ====================================================================="""
    FEAT_HEADER = """# =====================================================================
# Profile (behavior-history) features, computed from what each person did in
# the simulation (events.csv), never invented. {scope}
# Kinds: action_per_week (action), category_minutes_per_day (category).
# ====================================================================="""

    def __init__(self, cfg_dir: Path, schema, cat):
        self.cfg_dir, self.schema, self.cat = cfg_dir, schema, cat
        self.gen_path = cfg_dir / "persona_schema.generated.yaml"
        self.sub_dir = cfg_dir / "persona_subdomains"
        self.feat_path = cfg_dir / "profile_features.yaml"
        self.feat_sub_dir = cfg_dir / "profile_subdomains"
        self.features = {f["id"]: dict(f, scope="generic")
                         for f in read_yaml(self.feat_path, {}).get("features", [])}
        self.subdomains = {}
        for p in sorted(self.sub_dir.glob("*.yaml")) if self.sub_dir.exists() else []:
            d = read_yaml(p, {})
            self.subdomains[p.stem] = dict(description=d.get("description", ""), path=p,
                                           attributes=[a["id"] for a in d.get("attributes", [])])
        self.feat_subdomains = {}
        for p in sorted(self.feat_sub_dir.glob("*.yaml")) if self.feat_sub_dir.exists() else []:
            d = read_yaml(p, {})
            self.feat_subdomains[p.stem] = dict(description=d.get("description", ""), path=p,
                                                features={f["id"]: dict(f, scope=p.stem) for f in d.get("features", [])})

    # real survey answers each person carries (persona_source: populace)
    pop_cols: dict = {}      # usable as grouping traits (2-7 answers)
    pop_all: dict = {}       # usable as a direct answer (2-15 answers)

    def set_populace(self, people, codebook: Path):
        self.pop_cols, self.pop_all = {}, {}
        if not people.pop:
            return
        book = read_yaml(codebook, {}) if codebook.exists() else {}
        # derived: party in 3 (leaners counted with their party, the usual polling practice);
        # gss_partyid itself has 8 answers, too many to group by
        party3 = {"strong democrat": "Democrat", "not very strong democrat": "Democrat",
                  "independent, close to democrat": "Democrat", "strong republican": "Republican",
                  "not very strong republican": "Republican", "independent, close to republican": "Republican",
                  "independent (neither, no response)": "Independent", "other party": "Independent"}
        for d in people.pop.values():
            v = party3.get(str(d.get("gss_partyid", "")).lower())
            if v:
                d["gss_party3"] = v
        book = dict(book, gss_party3=dict(question="Party (GSS party ID; leaners counted with their party)",
                                          source="gss"))
        vals = defaultdict(Counter)
        for d in people.pop.values():
            for c, v in d.items():
                if c.startswith(("gss_", "shed_", "nhanes_", "atus_", "ce_", "ced_", "twin_", "nfcs_")) and v not in (None, "") \
                        and not c.endswith("_id"):
                    vals[c][str(v)] += 1
        for c, cnt in vals.items():
            info = book.get(c) or {}
            entry = dict(question=info.get("question", c), source=info.get("source", c.split("_")[0]),
                         values=[v for v, _ in cnt.most_common()])
            if 2 <= len(cnt) <= 15:
                self.pop_all[c] = entry
            if 2 <= len(cnt) <= 7:
                self.pop_cols[c] = entry

    # what the planner sees
    def catalog_text(self) -> str:
        s = self.schema
        L = []
        if self.pop_all:
            L.append("REAL SURVEY ANSWERS every person already has (from POPULACE: GSS, Fed SHED, CDC NHANES, BLS time use and spending; "
                     "id: question [answers]). twin_ answers come from Twin-2K-500 (personality, money games, values); nfcs_ from FINRA NFCS (scams, phone payments, financial literacy). Prefer these over inventing new attributes:")
            for c, e in self.pop_all.items():
                tag = "" if c in self.pop_cols else " (direct answer only; too many answers to group by)"
                L.append(f"  {c}: {e['question']} [{' | '.join(e['values'])}]{tag}")
        L.append("PERSONA ATTRIBUTES (main persona; id: values):")
        fam = defaultdict(list)
        for k in s.order:
            a = s.attrs[k]
            if a.get("family"):
                fam[a["family"]].append(a.get("item", k))
            else:
                L.append(f"  {k}: {' | '.join(a['values'])}")
        L.append("PERSONA ATTRIBUTE FAMILIES (one attribute per item, id = <family>_<item>):")
        for f, items in fam.items():
            vals = " | ".join(s.attrs[f"{f}_{items[0]}"]["values"])
            L.append(f"  {f}_<item> ({vals}) for items: {', '.join(items)}")
        L.append("PERSONA SUBDOMAINS (narrow attribute sets; select by name to load):")
        for n, d in self.subdomains.items():
            L.append(f"  {n}: {d['description']} [attributes: {', '.join(d['attributes'])}]")
        if not self.subdomains:
            L.append("  (none yet)")
        L.append("PROFILE FEATURES (from simulated behavior history):")
        for f in self.features.values():
            L.append(f"  {f['id']}: {f.get('description', '')} [{' | '.join(f['labels'])}]")
        for n, d in self.feat_subdomains.items():
            for f in d["features"].values():
                L.append(f"  {f['id']} (profile subdomain {n}): {f.get('description', '')} [{' | '.join(f['labels'])}]")
        L.append("PROFILE FEATURE KINDS you may define: " + "; ".join(f"{k}: {v}" for k, v in FEATURE_KINDS.items()))
        L.append("ACTIONS in the simulation: " + ", ".join(self.cat.ids))
        L.append("CATEGORIES: " + ", ".join(self.cat.categories))
        return "\n".join(L)

    def load_subdomain(self, name: str):
        if name in self.subdomains and name not in self.schema.subdomains_loaded:
            self.schema.extend(self.subdomains[name]["path"], name)

    def feature(self, fid: str):
        if fid in self.features:
            return self.features[fid]
        for d in self.feat_subdomains.values():
            if fid in d["features"]:
                return d["features"][fid]
        return None

    # ---------------------------------------------------------------- additions
    def check_attribute(self, a: dict, pending: dict) -> str | None:
        if not ID_RE.match(str(a.get("id", ""))):
            return "id must be snake_case"
        if a["id"] in self.schema.attrs or a["id"] in pending:
            return "already exists"
        vals = a.get("values") or {}
        if not (2 <= len(vals) <= 7) or any(float(w) <= 0 for w in vals.values()):
            return "needs 2-7 values with positive weights"
        for p, d in (a.get("depends") or {}).items():
            src = self.schema.attrs.get(p) or pending.get(p)
            if src is None:
                return f"depends on unknown attribute {p}"
            for pv, mm in d.items():
                if str(pv) not in src["values"]:
                    return f"depends on {p}={pv}, not one of its values"
                if any(str(cv) not in vals for cv in mm):
                    return f"depends multipliers name values it doesn't have"
        return None

    def check_feature(self, f: dict) -> str | None:
        if not ID_RE.match(str(f.get("id", ""))):
            return "id must be snake_case"
        if self.feature(f["id"]) or f["id"] in self.schema.attrs:
            return "already exists"
        if f.get("kind") not in FEATURE_KINDS:
            return f"kind must be one of {list(FEATURE_KINDS)}"
        if f["kind"] == "action_per_week" and f.get("action") not in self.cat.idx:
            return f"unknown action {f.get('action')}"
        if f["kind"] == "category_minutes_per_day" and f.get("category") not in self.cat.categories:
            return f"unknown category {f.get('category')}"
        b, lab = f.get("bins") or [], f.get("labels") or []
        if len(b) < 1 or len(lab) != len(b) + 1 or any(b[i] >= b[i + 1] for i in range(len(b) - 1)):
            return "bins must be increasing cut points and labels one longer than bins"
        return None

    def add_attribute(self, a: dict):
        clean = {k: a[k] for k in ("id", "description", "values", "depends") if k in a}
        clean["group"] = a.get("group", "survey")
        clean["added_for"] = a.get("added_for", "")
        if a.get("scope") == "generic":
            d = read_yaml(self.gen_path, {"attributes": []})
            d.setdefault("attributes", []).append(clean)
            write_yaml(self.gen_path, d, self.GEN_HEADER)
            self.schema._add(dict(clean))
            self.schema.generated_ids.append(clean["id"])
            self.schema._check_and_order()
            return f"main persona (persona_schema.generated.yaml)"
        name = re.sub(r"[^a-z0-9_]", "_", str(a.get("subdomain") or "misc").lower())
        path = self.sub_dir / f"{name}.yaml"
        d = read_yaml(path, {"subdomain": name, "description": a.get("subdomain_description", ""), "attributes": []})
        if not d.get("description"):
            d["description"] = a.get("subdomain_description", "")
        d.setdefault("attributes", []).append(clean)
        write_yaml(path, d, self.SUB_HEADER)
        self.subdomains[name] = dict(description=d["description"], path=path,
                                     attributes=[x["id"] for x in d["attributes"]])
        if name in self.schema.subdomains_loaded:
            self.schema._add(dict(clean))
            self.schema._check_and_order()
        else:
            self.schema.extend(path, name)
        return f"persona subdomain '{name}' (persona_subdomains/{name}.yaml)"

    def add_feature(self, f: dict):
        clean = {k: f[k] for k in ("id", "description", "kind", "action", "category", "bins", "labels") if k in f}
        clean["added_for"] = f.get("added_for", "")
        if f.get("scope") == "generic":
            d = read_yaml(self.feat_path, {"features": []})
            d.setdefault("features", []).append(clean)
            write_yaml(self.feat_path, d, self.FEAT_HEADER.format(scope="GENERIC: part of every profile."))
            self.features[clean["id"]] = dict(clean, scope="generic")
            return "main profile (profile_features.yaml)"
        name = re.sub(r"[^a-z0-9_]", "_", str(f.get("subdomain") or "misc").lower())
        path = self.feat_sub_dir / f"{name}.yaml"
        d = read_yaml(path, {"subdomain": name, "description": f.get("subdomain_description", ""), "features": []})
        d.setdefault("features", []).append(clean)
        write_yaml(path, d, self.FEAT_HEADER.format(scope=f"SUBDOMAIN '{name}': narrow, selectable later."))
        self.feat_subdomains.setdefault(name, dict(description=d.get("description", ""), path=path, features={}))
        self.feat_subdomains[name]["features"][clean["id"]] = dict(clean, scope=name)
        return f"profile subdomain '{name}' (profile_subdomains/{name}.yaml)"


# ------------------------------------------------------------------ population with history
class People:
    """Personas from a run (personas.jsonl + population.json) and their simulated history (events.csv)."""

    def __init__(self, run_dir: Path):
        pj, pop, ev = run_dir / "personas.jsonl", run_dir / "population.json", run_dir / "events.csv"
        for p in (pj, pop):
            if not p.exists():
                raise ConfigError(f"{p} not found: run `python run.py` first (survey mode answers for a simulated population)")
        self.dims, self.pop = {}, {}
        with open(pj) as f:
            for line in f:
                r = json.loads(line)
                self.dims[r["persona_id"]] = dict(r["dimensions"])
                if r.get("populace"):
                    self.pop[r["persona_id"]] = r["populace"]
        P = json.loads(pop.read_text())
        self.users = [(u["uid"], u["persona_id"]) for u in P["users"] if u.get("persona_id") in self.dims]
        if not self.users:
            raise ConfigError("population.json has no users linked to personas.jsonl (needs persona_source: schema)")
        self.ev_path = ev if ev.exists() else None
        self.history = None
        if self.ev_path and ev.stat().st_mtime + 5 < pop.stat().st_mtime:
            print("  note: events.csv is older than population.json; history features may not match. "
                  "Re-run `python run.py` to refresh.")

    def load_history(self):
        if self.history is not None:
            return
        if self.ev_path is None:
            raise ConfigError("history features need events.csv: run `python run.py` without --no-events")
        cnt = defaultdict(Counter)
        mins = defaultdict(Counter)
        t_min, t_max = None, None
        with open(self.ev_path, newline="") as f:
            for r in csv.DictReader(f):
                cnt[r["user_id"]][r["action"]] += 1
                mins[r["user_id"]][r["category"]] += float(r["dwell_min"])
                s = r["start"]
                t_min = s if t_min is None or s < t_min else t_min
                t_max = s if t_max is None or s > t_max else t_max
        fmt = "%Y-%m-%d %H:%M"
        self.days = max(1.0, (datetime.strptime(t_max, fmt) - datetime.strptime(t_min, fmt)).total_seconds() / 86400)
        self.history = (cnt, mins)

    def feature_value(self, uid: str, f: dict) -> str:
        cnt, mins = self.history
        if f["kind"] == "action_per_week":
            x = cnt[uid][f["action"]] / self.days * 7
        else:
            x = mins[uid][f["category"]] / self.days
        return f["labels"][int(np.searchsorted(f["bins"], x, side="right"))]


# ------------------------------------------------------------------ the AI (mock or Claude)
PLAN_SYSTEM = """You design survey simulations for humansim, a simulator of people's daily behavior.
Given a survey question and the catalog of what humansim knows about each simulated person, decide:
1. grouping: the 3 to 5 traits that most change how people would answer, most important first.
   Use existing attribute ids, family attribute ids (<family>_<item>), profile feature ids, or new ones you define.
2. new_persona_attributes: traits that are needed but MISSING. Prefer existing ones; add only what is clearly
   needed. For each: id (snake_case), description, values {value: population weight}, optional depends
   {existing_attribute: {its_value: {your_value: multiplier}}} so it is drawn consistently with what we know,
   scope "generic" (useful for many future questions about people in general) or "subdomain" (narrow, e.g. only
   for health apps), and for subdomain a short subdomain name + subdomain_description.
3. use_subdomains: existing persona subdomains worth loading for this question.
4. new_profile_features: behavior-history features computed from the simulation (never invented values), using
   the allowed kinds, with bins (increasing cut points) and labels (one more than bins), and scope as above.
5. same_question: if the catalog lists REAL SURVEY ANSWERS and one of them asks essentially the same thing as
   this question, give {"column": id, "map": {real answer: option or null}} mapping every real answer to the
   closest option (null = no matching option). Then people's real answers are used instead of asking you.
   Otherwise null. Grouping may use REAL SURVEY ANSWERS ids too.
Reply with ONLY JSON: {"grouping": [...], "use_subdomains": [...], "new_persona_attributes": [...],
"new_profile_features": [...], "same_question": null, "reasoning": "one or two sentences"}"""

ANSWER_SYSTEM = """You estimate how groups of REAL people would answer a survey question. People are less
consistent and less enthusiastic than they claim; spread answers realistically, and don't make every group
alike. For each group, give how many out of 100 such people pick each option (whole numbers summing to 100).
Reply with ONLY JSON: {"<group id>": {"<option>": count, ...}, ...}"""


class AI:
    def __init__(self, backend: str, model: str, cache_dir: Path):
        self.backend, self.model = backend, model
        self.tape_path = cache_dir / "survey_tape.json"
        self.plan_path = cache_dir / "survey_plans.json"
        self.tape = json.loads(self.tape_path.read_text()) if self.tape_path.exists() else {}
        # group answers updated with real survey answers (the AI's own answer stays in `tape`)
        self.data_path = cache_dir / "survey_tape_data.json"
        self.tape_data = json.loads(self.data_path.read_text()) if self.data_path.exists() else {}
        self.plans = json.loads(self.plan_path.read_text()) if self.plan_path.exists() else {}
        self.stats = dict(calls=0, groups_asked=0, groups_from_tape=0, groups_from_real=0, in_tok=0, out_tok=0)
        self.client = None
        self.budget = float("inf")
        self.spent_est = 0.0

    def _charge(self, usd: float, what: str):
        if self.spent_est + usd > self.budget:
            raise ConfigError(f"{what}: estimated ${self.spent_est + usd:.2f} would exceed the budget "
                              f"${self.budget:.2f} (raise --budget-usd or lower --max-groups)")
        self.spent_est += usd

    def _client(self):
        if self.client is None:
            try:
                import anthropic
            except ImportError:
                raise ConfigError("pip install anthropic (needed for --backend anthropic)")
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise ConfigError("ANTHROPIC_API_KEY not set (needed for --backend anthropic)")
            self.client = anthropic.Anthropic()
        return self.client

    def _call(self, system: str, user: str, max_tokens: int) -> dict:
        err = None
        for attempt in range(3):
            try:
                msg = self._client().messages.create(
                    model=self.model, max_tokens=max_tokens,
                    system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                    messages=[{"role": "user", "content": user}])
                self.stats["calls"] += 1
                self.stats["in_tok"] += msg.usage.input_tokens
                self.stats["out_tok"] += msg.usage.output_tokens
                return json_from_text("".join(b.text for b in msg.content if getattr(b, "type", "") == "text"))
            except Exception as e:
                err = e
                time.sleep(2 ** attempt)
        raise ConfigError(f"AI call failed 3 times: {err}")

    def usd(self, calls: int, in_tok: int, out_tok: int) -> float:
        if self.backend == "mock":
            return 0.0
        pin, pout = PRICES[next((k for k in PRICES if k in self.model), "sonnet")]
        return calls * (in_tok * pin + out_tok * pout) / 1e6

    # -------------------------------------------------------------- plan
    def plan(self, q: dict, know: Knowledge) -> dict:
        catalog = know.catalog_text()
        key = qhash(PROMPT_VERSION, self.backend, self.model if self.backend != "mock" else "-",
                    q["question"], q["options"], catalog)
        if key in self.plans:
            return dict(self.plans[key], cached=True)
        if self.backend == "mock":
            out = mock_plan(q, know)
        else:
            user = (f"QUESTION: {q['question']}\nOPTIONS: {' | '.join(q['options'])}\n"
                    f"AUDIENCE: {q.get('audience') or 'everyone'}\n\n{catalog}")
            self._charge(self.usd(1, len(PLAN_SYSTEM + user) / 4, 1500), "planning")
            out = self._call(PLAN_SYSTEM, user, 2500)
        self.plans[key] = out
        self._save()
        return dict(out, cached=False)

    # -------------------------------------------------------------- answers per group
    def answer_groups(self, q: dict, groups: dict[str, str], batch: int = 12, use_real: bool = True) -> dict[str, dict]:
        """groups: group id -> plain description. Returns group id -> {option: share}.
        Also sets self.last_keys (group id -> tape key) and self.last_ai (the AI's own answers).
        With use_real, groups already updated with real survey answers use that version."""
        base = (PROMPT_VERSION, self.backend, self.model if self.backend != "mock" else "-", q["question"], q["options"])
        out, todo = {}, {}
        self.last_keys = {}
        for gid, desc in groups.items():
            k = qhash(*base, desc)
            self.last_keys[gid] = k
            if k in self.tape:
                out[gid] = self.tape[k]
                self.stats["groups_from_tape"] += 1
            else:
                todo[gid] = (k, desc)
        if todo:
            items = list(todo.items())
            chunks = [items[i:i + batch] for i in range(0, len(items), batch)]
            self._charge(self.usd(len(chunks), 600 + 40 * batch, 25 * batch * len(q["options"])),
                         f"asking {len(items)} groups")

            def one(chunk):
                if self.backend == "mock":
                    return {gid: mock_answer(q, desc) for gid, (k, desc) in chunk}
                user = (f"QUESTION: {q['question']}\nOPTIONS: {json.dumps(q['options'])}\nGROUPS:\n" +
                        "\n".join(f"  {gid}: {desc}" for gid, (k, desc) in chunk))
                return self._call(ANSWER_SYSTEM, user, 120 + 60 * len(chunk) * len(q["options"]))

            with ThreadPoolExecutor(max_workers=1 if self.backend == "mock" else 6) as ex:
                for chunk, got in zip(chunks, ex.map(one, chunks)):
                    for gid, (k, desc) in chunk:
                        dist = normalize(got.get(gid), q["options"])
                        if dist is None:
                            continue
                        self.tape[k] = dist
                        out[gid] = dist
                        self.stats["groups_asked"] += 1
            self._save()
        self.last_ai = dict(out)
        if use_real:
            for gid, k in self.last_keys.items():
                if k in self.tape_data and gid in out:
                    out[gid] = self.tape_data[k]["dist"]
                    self.stats["groups_from_real"] += 1
        return out

    def save_real(self, updates: dict):
        """updates: tape key -> {dist, n_exact, ...}"""
        self.tape_data.update(updates)
        self.data_path.parent.mkdir(parents=True, exist_ok=True)
        self.data_path.write_text(json.dumps(self.tape_data))

    def _save(self):
        self.tape_path.parent.mkdir(parents=True, exist_ok=True)
        self.tape_path.write_text(json.dumps(self.tape))
        self.plan_path.write_text(json.dumps(self.plans, indent=1))


def normalize(d, options):
    if not isinstance(d, dict):
        return None
    v = np.array([max(0.0, float(d.get(o, 0) or 0)) for o in options])
    if v.sum() <= 0:
        return None
    v = v / v.sum()
    return {o: round(float(x), 4) for o, x in zip(options, v)}


# ------------------------------------------------------------------ mock AI (rule-based, for testing)
MOCK_TOPICS = [
    (r"\$|pay|price|cost|subscri|per month|/month", ["price_sensitivity", "frugality", "subscription_count"]),
    (r"calorie|diet|weight|food|meal|nutrition", ["tracks_calories", "diet_style", "fitness_level"]),
    (r"\bai\b|app|phone|tech", ["early_adopter", "ai_assistant_use", "digital_literacy"]),
    (r"privacy|data|track", ["privacy_concern"]),
]
POS = ["spender", "splurger", "low", "currently", "daily", "often", "several", "subscribes", "early", "lose weight",
       "athletic", "fit", "pays for several", "heavy", "6-10", "10+", "high trust"]
NEG = ["frugal", "never", "high", "avoid", "not interested", "rarely", "sedentary", "0-2", "low trust", "skeptic"]


STOP = {"what", "your", "with", "that", "this", "would", "have", "about", "from", "they", "there", "their", "which",
        "most", "much", "many", "more", "some", "when", "were", "been", "does", "into", "other", "people", "think"}


def mock_plan(q: dict, know: Knowledge) -> dict:
    text = (q["question"] + " " + " ".join(q["options"])).lower()
    attrs = know.schema.attrs
    grouping, new_attrs, new_feats, subs = [], [], [], []
    money = re.search(r"\$|pay|price|cost|subscri|per month|/month", text)
    health = re.search(r"calorie|diet|weight|nutrition", text)
    if money:
        if "pays_for_apps" not in attrs:
            new_attrs.append(dict(id="pays_for_apps", scope="generic",
                                  description="whether the person already pays for apps or app subscriptions",
                                  values={"Never pays for apps": 45, "Pays for one or two": 40, "Pays for several": 15},
                                  depends={"frugality": {"Frugal saver": {"Never pays for apps": 2.0, "Pays for several": 0.4},
                                                         "Splurger": {"Pays for several": 3.0}},
                                           "subscription_count": {"0-2": {"Never pays for apps": 2.0},
                                                                  "10+": {"Pays for several": 3.0}}}))
        grouping += ["pays_for_apps", "price_sensitivity"]
    if health:
        if "health_tracking" in know.subdomains:
            subs.append("health_tracking")
        elif "calorie_tracking_goal" not in attrs:
            new_attrs.append(dict(id="calorie_tracking_goal", scope="subdomain", subdomain="health_tracking",
                                  subdomain_description="goals and habits around tracking food, calories and fitness",
                                  description="main reason the person would track calories",
                                  values={"Lose weight": 35, "Stay healthy": 25, "Build muscle": 10,
                                          "Doctor's advice": 5, "Not interested": 25},
                                  depends={"tracks_calories": {"Never": {"Not interested": 3.0},
                                                               "Currently": {"Not interested": 0.1}}}))
        if not know.feature("calorie_app_use"):
            new_feats.append(dict(id="calorie_app_use", scope="generic", kind="action_per_week",
                                  action="app_calorie_tracker",
                                  description="how often the person used a calorie app in the simulation",
                                  bins=[0.5, 4], labels=["Not using", "A few times a week", "Most days"]))
        grouping += ["calorie_tracking_goal", "calorie_app_use"]
    for pat, ids in MOCK_TOPICS:
        if re.search(pat, text):
            grouping += [i for i in ids if i in attrs]
    same = None
    if know.pop_all:
        words = set(re.findall(r"[a-z]{4,}", q["question"].lower())) - STOP
        norm = lambda x: re.sub(r"[^a-z0-9]+", " ", str(x).lower()).strip()
        opts = {norm(o): o for o in q["options"]}
        best, same_score = [], 0
        for c, e in know.pop_all.items():
            cwords = set(re.findall(r"[a-z]{4,}", e["question"].lower())) - STOP
            overlap = len(words & cwords)
            close = overlap and overlap >= len(words) / 2 and overlap >= len(cwords) / 2   # most words of both
            if close and overlap > same_score and {norm(v) for v in e["values"]} <= set(opts):
                same, same_score = dict(column=c, map={v: opts[norm(v)] for v in e["values"]}), overlap
            if overlap and c in know.pop_cols:
                best.append((overlap, c))
        grouping = [c for _, c in sorted(best, reverse=True)[:2]] + grouping
    seen = []
    for g in grouping:
        if g not in seen:
            seen.append(g)
    return dict(grouping=seen[:5], use_subdomains=subs, new_persona_attributes=new_attrs,
                new_profile_features=new_feats, same_question=same,
                reasoning="(mock) picked traits by keywords in the question; real Claude reasons about it")


def mock_answer(q: dict, desc: str) -> dict:
    d = desc.lower()
    score = sum(0.6 for w in POS if w in d) - sum(0.6 for w in NEG if w in d)
    score += (int(hashlib.sha1(desc.encode()).hexdigest()[:4], 16) / 65535 - 0.5) * 0.6   # group quirks
    k = len(q["options"])
    if q.get("ordered", True):
        # options are listed most-positive first; ordered-logit style spread
        cuts = np.linspace(-1.5, 1.5, k - 1) + score - 0.8      # higher score -> more first-option answers
        cdf = np.concatenate([[0.0], 1 / (1 + np.exp(-cuts)), [1.0]])
        p = np.diff(cdf)
    else:
        p = np.exp(np.random.default_rng(int(qhash(desc), 16) % 2 ** 32).normal(0, 0.6, k))
    p = np.round(100 * p / p.sum())
    return {o: float(x) for o, x in zip(q["options"], p)}


# ------------------------------------------------------------------ the survey
def describe(trait: str, value: str, know: Knowledge) -> str:
    if trait in know.pop_cols:
        return f"{know.pop_cols[trait]['question']}: {value}"
    f = know.feature(trait)
    name = f.get("description", trait) if f else (know.schema.attrs.get(trait, {}).get("description") or trait)
    return f"{name}: {value}" if f else f"{trait.replace('_', ' ')}: {value}"


def spread(groups, gids, dist, opts, seed: int, taste_sd: float):
    """Each person draws from their group's answer spread, plus a little personal taste."""
    rng = np.random.default_rng(seed + 99)
    answers = []
    for key, members in groups.items():
        gid = gids[key]
        if gid not in dist:
            continue
        p = np.array([dist[gid][o] for o in opts]) + 1e-6
        for i in members:
            w = np.log(p) + rng.normal(0, taste_sd, len(opts))
            w = np.exp(w - w.max())
            answers.append((i, gid, opts[int(rng.choice(len(opts), p=w / w.sum()))]))
    return answers


def run_survey(q: dict, know: Knowledge, people: People, ai: AI, seed: int = 0, max_groups: int = 300,
               taste_sd: float = 0.3, log=print, use_real: bool = True, group_by: list | None = None) -> dict:
    # 1) plan
    plan = ai.plan(q, know)
    log(f"plan ({'from cache' if plan.get('cached') else ai.backend}): {plan.get('reasoning', '')}")
    added = []
    pending = {}
    for name in plan.get("use_subdomains") or []:
        if name in know.subdomains:
            know.load_subdomain(name)
            added.append(("reused persona subdomain", name, ""))
    for a in plan.get("new_persona_attributes") or []:
        if a.get("id") in know.schema.attrs:
            continue                                         # added on an earlier run of this plan
        a["added_for"] = q["question"][:120]
        why = know.check_attribute(a, pending)
        if why:
            added.append(("REJECTED attribute", a.get("id"), why))
            continue
        where = know.add_attribute(a)
        added.append(("new attribute", a["id"], where))
    for f in plan.get("new_profile_features") or []:
        if know.feature(f.get("id", "")):
            continue
        f["added_for"] = q["question"][:120]
        why = know.check_feature(f)
        if why:
            added.append(("REJECTED feature", f.get("id"), why))
            continue
        where = know.add_feature(f)
        added.append(("new profile feature", f["id"], where))
    # attributes from subdomains that the grouping names but were not loaded yet
    for g in plan.get("grouping") or []:
        for n, d in know.subdomains.items():
            if g in d["attributes"]:
                know.load_subdomain(n)
    grouping = [g for g in (plan.get("grouping") or [])
                if g in know.schema.attrs or know.feature(g) or g in know.pop_cols]
    if group_by:                                   # the user overrides the AI's choice
        usable = set(know.schema.attrs) | set(know.pop_cols)
        bad = [g for g in group_by if g not in usable and not know.feature(g)]
        if bad:
            import difflib
            hint = sorted({m for b in bad for m in difflib.get_close_matches(b, usable, n=4, cutoff=0.6)})
            raise ConfigError(f"--group-by: unknown or not groupable {bad}. Similar names: {hint or 'none'}. "
                              "Groupable traits have 2-7 answers.")
        log(f"  grouping set by --group-by: {group_by} (AI had suggested {grouping})")
        grouping = list(group_by)
    same = plan.get("same_question") or None
    if same and (same.get("column") not in know.pop_all or not isinstance(same.get("map"), dict)):
        log(f"  plan named a real-survey match that is not usable: {same}")
        same = None
    if same:   # results are broken down by other traits, not by the answer itself
        grouping = [g for g in grouping if g != same.get("column")] or \
                   [g for g in ("age_bracket", "income_band") if g in know.schema.attrs]
    if not grouping and not same:
        raise ConfigError("the plan named no usable grouping traits")
    if any(know.feature(g) for g in grouping):
        people.load_history()

    # 2) fill: new attributes drawn for everyone, conditioned on what we know
    schema = know.schema
    rows = []
    aud = q.get("audience") or {}
    for uid, pid in people.users:
        known = {k: v for k, v in people.dims[pid].items() if k in schema.attrs and v in schema.attrs[k]["values"]}
        missing = [g for g in grouping if g in schema.attrs and g not in known]
        dims = known
        if missing:
            rng = np.random.default_rng((seed, int(qhash(pid), 16) % 2 ** 32))
            dims = schema.sample(rng, pid, fixed=known)["dimensions"]
        if any(str(dims.get(k)) not in [str(x) for x in v] for k, v in aud.items()):
            continue
        popd = people.pop.get(pid, {})
        vals = {g: (str(popd.get(g)) if popd.get(g) is not None else "no answer") if g in know.pop_cols
                else (people.feature_value(uid, know.feature(g)) if know.feature(g) else dims[g]) for g in grouping}
        rows.append((uid, pid, vals))
    if not rows:
        raise ConfigError("nobody in the population matches the audience")

    # 3) group (drop the least important trait while there are too many groups)
    use = list(grouping)
    while True:
        groups = defaultdict(list)
        for i, (_, _, vals) in enumerate(rows):
            groups[tuple(vals[g] for g in use)].append(i)
        if len(groups) <= max_groups or len(use) <= 1:
            break
        log(f"  {len(groups)} groups > {max_groups}: dropping '{use[-1]}' from the grouping")
        use = use[:-1]
    gids = {key: f"G{j + 1}" for j, key in enumerate(sorted(groups, key=lambda k: -len(groups[k])))}
    descs = {gids[key]: "; ".join(describe(t, v, know) for t, v in zip(use, key)) for key in groups}

    # 4a) the question was already asked in a real survey: use people's real answers, no AI
    if same:
        col, mp = same["column"], {str(k): v for k, v in same["map"].items()}
        mapped = {}
        for i, (uid, pid, _) in enumerate(rows):
            v = people.pop.get(pid, {}).get(col)
            o = mp.get(str(v)) if v is not None else None
            if o in q["options"]:
                mapped[i] = o
        if len(mapped) >= 0.7 * len(rows):
            gid_of = {i: gids[key] for key, members in groups.items() for i in members}
            answers = [(i, gid_of[i], o) for i, o in mapped.items()]
            dist = {}
            for key, members in groups.items():
                c = Counter(mapped[i] for i in members if i in mapped)
                tot = sum(c.values())
                if tot:
                    dist[gids[key]] = {o: round(c[o] / tot, 4) for o in q["options"]}
            log(f"  answered from real survey data: {col} ({know.pop_all[col]['source'].upper()}: "
                f"\"{know.pop_all[col]['question']}\"); no AI answers needed")
            return dict(plan=plan, added=added, grouping=grouping, used=use, rows=rows, groups=groups, gids=gids,
                        descs=descs, dist=dist, ai_dist={}, keys={g: "populace" for g in gids.values()},
                        answers=answers, seed=seed, taste_sd=taste_sd,
                        source=dict(kind="populace", column=col, map=mp, n_mapped=len(mapped), n=len(rows),
                                    question=know.pop_all[col]["question"], survey=know.pop_all[col]["source"]))
        log(f"  real-survey match {col} covers only {len(mapped)}/{len(rows)} people; asking the AI instead")
        if not grouping:
            raise ConfigError("the plan named no usable grouping traits")

    # 4) ask once per group (tape)
    dist = ai.answer_groups(q, descs, use_real=use_real)

    # 5) spread: each person draws from their group's spread + a little personal taste
    answers = spread(groups, gids, dist, q["options"], seed, taste_sd)
    return dict(plan=plan, added=added, grouping=grouping, used=use, rows=rows, groups=groups, gids=gids,
                descs=descs, dist=dist, ai_dist=dict(ai.last_ai), keys=dict(ai.last_keys), answers=answers,
                seed=seed, taste_sd=taste_sd, source=dict(kind="ai"))


def shares(answers, opts):
    c = Counter(a for _, _, a in answers)
    n = max(1, len(answers))
    return {o: c[o] / n for o in opts}, n


def ci95(p, n):
    h = 1.96 * math.sqrt(max(p * (1 - p), 1e-9) / max(n, 1))
    return max(0.0, p - h), min(1.0, p + h)


# ------------------------------------------------------------------ real survey answers
def load_real(path: Path, opts) -> list[dict]:
    """A real survey CSV: an 'answer' column (one of the options) + optional trait columns."""
    with open(path, newline="") as f:
        R = [{k: (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]
    if not R or "answer" not in R[0]:
        raise ConfigError(f"{path}: needs an 'answer' column")
    bad = sorted({r["answer"] for r in R} - set(opts))
    if bad:
        raise ConfigError(f"{path}: answers not among the options: {bad}")
    return R


def split_real(R: list[dict], holdout: float, seed: int):
    """Keep back a share of real answers to check the update honestly."""
    idx = np.random.default_rng((seed, 5)).permutation(len(R))
    n_hold = int(round(len(R) * holdout)) if holdout > 0 else 0
    hold = [R[i] for i in idx[:n_hold]]
    fit = [R[i] for i in idx[n_hold:]]
    return fit, hold


def machine_owned(know: Knowledge, attr: str):
    """Where an attribute the survey planner added lives (None for the hand-written main schema)."""
    for a in read_yaml(know.gen_path, {}).get("attributes", []) or []:
        if a["id"] == attr:
            return know.gen_path
    for d in know.subdomains.values():
        if attr in d["attributes"]:
            return d["path"]
    return None


def population_marginal(know: Knowledge, people: People, attr: str, seed: int) -> Counter:
    schema = know.schema
    c = Counter()
    for uid, pid in people.users:
        known = {k: v for k, v in people.dims[pid].items()
                 if k in schema.attrs and k != attr and v in schema.attrs[k]["values"]}
        rng = np.random.default_rng((seed, 17, int(qhash(pid), 16) % 2 ** 32))
        c[schema.sample(rng, pid, fixed=known)["dimensions"][attr]] += 1
    return c


def update_trait_weights(know: Knowledge, people: People, R: list[dict], n0: float, seed: int,
                         rounds: int = 3) -> list[dict]:
    """Real answers to a trait question move that trait's mix toward the real mix.
    Only traits the planner added (machine-written files) are changed; for traits in the
    hand-written persona_schema.yaml the change is reported, not written."""
    out = []
    if not R:
        return out
    schema = know.schema
    for col in R[0]:
        if col == "answer" or col not in schema.attrs:
            continue
        a = schema.attrs[col]
        vals = list(a["values"])
        got = Counter(r[col] for r in R if r.get(col) in a["values"])
        n = sum(got.values())
        skipped = sum(1 for r in R if r.get(col) and r[col] not in a["values"])
        if n == 0:
            continue
        path = machine_owned(know, col)
        cal = a.get("calibration") or {}
        base = {v: float(cal.get("prior_weights", {}).get(v, a["values"][v])) for v in vals}  # always from the AI's weights
        a["values"] = dict(base)
        sim = population_marginal(know, people, col, seed)
        tot = sum(sim.values()) or 1
        prior_share = {v: sim[v] / tot for v in vals}
        target = {v: (n0 * prior_share[v] + got[v]) / (n0 + n) for v in vals}
        w = dict(base)
        for _ in range(rounds):                    # rake: the mix depends on other traits too
            a["values"] = {v: max(w[v], 1e-6) for v in vals}
            sim = population_marginal(know, people, col, seed)
            tot = sum(sim.values()) or 1
            w = {v: a["values"][v] * (target[v] + 1e-4) / (sim[v] / tot + 1e-4) for v in vals}
        z = sum(w.values())
        w = {v: round(100 * w[v] / z, 3) for v in vals}
        rec = dict(attr=col, n=n, skipped=skipped, prior=prior_share, real={v: got[v] / n for v in vals},
                   target=target, written=str(path) if path else None)
        if path:
            a["values"] = dict(w)
            a["calibration"] = dict(source="data", n=n, prior_weights=base,
                                    target_shares={v: round(target[v], 4) for v in vals})
            d = read_yaml(path, {})
            for x in d.get("attributes", []):
                if x["id"] == col:
                    x["values"] = dict(w)
                    x["calibration"] = a["calibration"]
            write_yaml(path, d, know.GEN_HEADER if path == know.gen_path else know.SUB_HEADER)
        else:
            a["values"] = dict(base)              # hand-written schema: report only
        out.append(rec)
    return out


def tvd(a: dict, b: dict) -> float:
    """Share of answers that would have to move to turn one spread into the other."""
    return 0.5 * sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b))


def real_shares(R, opts):
    c = Counter(r["answer"] for r in R)
    n = max(1, len(R))
    return {o: c[o] / n for o in opts}


def sim_shares_by(res, answers, opts, trait=None, value=None):
    xs = [a for i, _, a in answers if trait is None or res["rows"][i][2][trait] == value]
    c = Counter(xs)
    n = max(1, len(xs))
    return {o: c[o] / n for o in opts}, len(xs)


def check_real(res, answers, hold: list[dict], opts, min_seg: int = 5) -> dict:
    """How close a set of simulated answers is to held-back real answers: overall, and by
    each grouping trait that the real CSV also has."""
    if not hold:
        return {}
    overall = tvd(sim_shares_by(res, answers, opts)[0], real_shares(hold, opts))
    segs, wsum, wtot = [], 0.0, 0
    for t in res["used"]:
        if t not in hold[0]:
            continue
        for v in sorted({r[t] for r in hold if r.get(t)}):
            hv = [r for r in hold if r.get(t) == v]
            if len(hv) < min_seg:
                continue
            simv, n_sim = sim_shares_by(res, answers, opts, t, v)
            if n_sim == 0:
                continue
            e = tvd(simv, real_shares(hv, opts))
            segs.append((t, v, len(hv), e))
            wsum += e * len(hv)
            wtot += len(hv)
    return dict(overall=overall, segment=(wsum / wtot) if wtot else float("nan"), segs=segs, n=len(hold))


def baseline_check(res, fit: list[dict], hold: list[dict], opts, min_seg: int = 5) -> dict:
    """The simple alternative: predict held-back answers with the other real answers' shares."""
    if not hold or not fit:
        return {}
    allfit = real_shares(fit, opts)
    overall = tvd(allfit, real_shares(hold, opts))
    wsum, wtot = 0.0, 0
    for t in res["used"]:
        if t not in hold[0]:
            continue
        for v in sorted({r[t] for r in hold if r.get(t)}):
            hv = [r for r in hold if r.get(t) == v]
            if len(hv) < min_seg:
                continue
            fv = [r for r in fit if r.get(t) == v]
            pred = real_shares(fv, opts) if len(fv) >= 3 else allfit
            wsum += tvd(pred, real_shares(hv, opts)) * len(hv)
            wtot += len(hv)
    return dict(overall=overall, segment=(wsum / wtot) if wtot else float("nan"))


def update_groups(res, q, R: list[dict], n0: float, nudge_n0: float, cycles: int = 25) -> tuple[dict, dict]:
    """Real answers update each group's saved answer.
    1) raking (standard survey weighting): for every grouping trait the real CSV has, the
       simulated answers of people with each value (e.g. price sensitivity = High) are pulled
       toward the real answers of people with that value, smoothed by nudge_n0 pretend answers.
       All traits are matched together, cycling, so this also moves groups that have no real
       respondents. Without trait columns, the overall answer mix is matched instead.
    2) exact update: real respondents whose traits match a group exactly update that group,
       with the raked answer counted as n0 pretend answers.
    Always starts from the AI's own answers, so re-running doesn't count real data twice."""
    opts = q["options"]
    used = res["used"]
    key_of = {gid: key for key, gid in res["gids"].items()}
    size = {res["gids"][key]: len(m) for key, m in res["groups"].items()}
    gl = [g for g in res["ai_dist"] if g in size]
    P = {g: np.array([res["ai_dist"][g][o] for o in opts]) + 1e-6 for g in gl}
    for g in gl:
        P[g] /= P[g].sum()
    cols = set(R[0]) if R else set()
    traits = [t for t in used if t in cols]

    def seg_share(members):
        tot = sum(size[g] for g in members)
        return sum(size[g] * P[g] for g in members) / tot if tot else None

    targets = []                                  # (member groups, smoothed real shares)
    if R:
        def smoothed(rows, members):
            sim = seg_share(members)
            if sim is None:
                return None
            c = Counter(r["answer"] for r in rows)
            n = len(rows)
            return (nudge_n0 * sim + np.array([c[o] for o in opts])) / (nudge_n0 + n)
        if traits:
            for t in traits:
                ti = used.index(t)
                for v in {r[t] for r in R if r.get(t)}:
                    members = [g for g in gl if key_of[g][ti] == v]
                    tgt = smoothed([r for r in R if r.get(t) == v], members)
                    if tgt is not None:
                        targets.append((members, tgt))
        else:
            targets.append((gl, smoothed(R, gl)))
        for _ in range(cycles):
            for members, tgt in targets:
                cur = seg_share(members)
                f = (tgt + 1e-6) / (cur + 1e-6)
                for g in members:
                    P[g] = P[g] * f
                    P[g] /= P[g].sum()
    prior = P
    exact = defaultdict(Counter)
    if R and all(t in cols for t in used):
        gid_of = {key: gid for key, gid in res["gids"].items()}
        for r in R:
            g = gid_of.get(tuple(r[t] for t in used))
            if g:
                exact[g][r["answer"]] += 1
    new, info = {}, dict(nudge_traits=traits, exact_groups=0, exact_rows=0)
    for gid, p in prior.items():
        c = exact.get(gid)
        if c:
            n = sum(c.values())
            p = (n0 * p + np.array([c[o] for o in opts])) / (n0 + n)
            info["exact_groups"] += 1
            info["exact_rows"] += n
        new[gid] = {o: round(float(x), 4) for o, x in zip(opts, p / p.sum())}
    info["exact_by_gid"] = {g: sum(c.values()) for g, c in exact.items()}
    return new, info
