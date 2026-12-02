#!/usr/bin/env python3
"""Survey mode: ask the simulated population any survey question ("tape on the wall").

    python run.py                                                  # once: a population with history
    python survey.py --question config/survey/questions/calorie_pro_price.yaml
    python survey.py --ask "Do you trust AI to estimate calories?" --options "Yes|Not sure|No"
    python survey.py --question ... --backend anthropic            # real Claude
    python survey.py --question ... --real my_real_answers.csv     # check against a small real survey

For each question the AI first decides what it needs to know about people: existing
traits, new GENERIC traits (added to the main persona: config/persona_schema.generated.yaml,
or profile: config/profile_features.yaml) or new NARROW traits (saved as subdomains in
config/persona_subdomains/ and config/profile_subdomains/, reusable for later questions).
Then it is asked once per group of similar people; the answers are saved and spread
to everyone in the group. Report: output/surveys/<name>.md
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from humansim.catalog import Catalog, ConfigError, load_yaml  # noqa: E402
from humansim.persona_schema import PersonaSchema  # noqa: E402
from humansim.survey import (AI, Knowledge, People, baseline_check, check_real, ci95, load_real,  # noqa: E402
                             real_shares, run_survey, shares, split_real, spread, update_groups,
                             update_trait_weights)


def pct(x):
    return f"{100 * x:.1f}%"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--question", help="question YAML (see config/survey/questions/)")
    ap.add_argument("--ask", help="question text (instead of --question)")
    ap.add_argument("--options", help="options separated by |, most positive first")
    ap.add_argument("--unordered", action="store_true", help="options are not a scale")
    ap.add_argument("--name", help="report name for --ask")
    ap.add_argument("--config", default=str(ROOT / "config"))
    ap.add_argument("--run-dir", default=str(ROOT / "output"), help="where run.py wrote personas/population/events")
    ap.add_argument("--backend", default="mock", help="mock (free pretend AI) | anthropic (Claude)")
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--max-groups", type=int, default=300)
    ap.add_argument("--group-by", help="comma list of traits to group by, overriding the AI's choice, "
                    "e.g. gss_party3,education,age_bracket")
    ap.add_argument("--taste-sd", type=float, default=0.3, help="personal variation around the group's spread")
    ap.add_argument("--budget-usd", type=float, default=2.0)
    ap.add_argument("--real", help="CSV of ALL real answers so far: 'answer' column + optional trait columns")
    ap.add_argument("--holdout", type=float, default=0.2, help="share of real answers kept back for the check (0 = none)")
    ap.add_argument("--prior-weight", type=float, default=10,
                    help="the AI's group answer counts as this many pretend answers")
    ap.add_argument("--nudge-weight", type=float, default=5,
                    help="pretend answers behind each trait segment when raking toward real answers")
    ap.add_argument("--trait-prior-weight", type=float, default=30,
                    help="the AI's trait mix counts as this many pretend answers")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    try:
        if a.question:
            q = load_yaml(Path(a.question))
        elif a.ask and a.options:
            q = dict(name=a.name or "adhoc", question=a.ask, options=[o.strip() for o in a.options.split("|")],
                     ordered=not a.unordered, audience={})
        else:
            raise ConfigError("give --question FILE, or --ask TEXT --options 'A|B|C'")
        if len(q.get("options", [])) < 2:
            raise ConfigError("a question needs at least 2 options")
        cfg_dir = Path(a.config)
        sim = load_yaml(cfg_dir / "simulation.yaml")
        cat = Catalog(cfg_dir, sim)
        schema = PersonaSchema(cfg_dir / "persona_schema.yaml", cat)
        know = Knowledge(cfg_dir, schema, cat)
        people = People(Path(a.run_dir))
        know.set_populace(people, ROOT / "data" / "populace" / "codebook.yaml")
        ai = AI(a.backend, a.model, ROOT / "cache")
        ai.budget = a.budget_usd
        print(f"survey: {q['question']}\n  {len(people.users):,} simulated people; backend {a.backend}"
              + (f"; {len(know.pop_all)} real survey answers per person (POPULACE)" if know.pop_all else ""))
        opts = q["options"]
        R = load_real(Path(a.real), opts) if a.real else None
        kw = dict(seed=a.seed, max_groups=a.max_groups, taste_sd=a.taste_sd,
                  group_by=[g.strip() for g in a.group_by.split(",") if g.strip()] if a.group_by else None)
        res = run_survey(q, know, people, ai, use_real=not R, **kw)
        real = None
        if R and res["source"]["kind"] == "populace":
            raise ConfigError("this question was answered from real POPULACE survey data, so --real is not needed")
        if R:
            # a) real answers to trait questions fix the mix of traits the AI added; refill if any changed
            tw = update_trait_weights(know, people, R, a.trait_prior_weight, a.seed)
            if any(t["written"] for t in tw):
                print("  trait mix updated from real answers; refilling the population")
                res = run_survey(q, know, people, ai, use_real=False, log=lambda *x: None, **kw)
            # b) honest check: update with part of the real answers, test on the rest
            fit, hold = split_real(R, a.holdout, a.seed)
            before = check_real(res, res["answers"], hold, opts)
            d_fit, _ = update_groups(res, q, fit, a.prior_weight, a.nudge_weight)
            after = check_real(res, spread(res["groups"], res["gids"], d_fit, opts, a.seed, a.taste_sd), hold, opts)
            base = baseline_check(res, fit, hold, opts)
            # c) final update with ALL real answers, saved next to the AI's tape
            d_all, info = update_groups(res, q, R, a.prior_weight, a.nudge_weight)
            ai.save_real({res["keys"][g]: dict(dist=d, n_exact=info["exact_by_gid"].get(g, 0), n_real=len(R),
                                               nudge_traits=info["nudge_traits"], source="llm+data")
                          for g, d in d_all.items()})
            ai_answers = res["answers"]
            res["dist"] = d_all
            res["answers"] = spread(res["groups"], res["gids"], d_all, opts, a.seed, a.taste_sd)
            real = dict(n=len(R), fit=len(fit), hold=len(hold), tw=tw, before=before, after=after, base=base,
                        info=info, ai_shares=shares(ai_answers, opts)[0], real_shares=real_shares(R, opts))
    except ConfigError as e:
        raise SystemExit(f"CONFIG ERROR: {e}")

    sh, n = shares(res["answers"], opts)
    L = []
    P = L.append
    P(f"# Survey: {q['question']}\n")
    P(f"{n:,} simulated people answered" + (f" (audience: {q['audience']})" if q.get("audience") else "") +
      f". Backend: {a.backend}" + (f" ({a.model})" if a.backend != "mock" else " (pretend AI, for testing)") + ".\n")
    P("## 1. What the AI decided it needed to know\n")
    P(f"- Reasoning: {res['plan'].get('reasoning', '')}")
    P(f"- Grouping traits (most important first): {', '.join(res['grouping'])}")
    if res["used"] != res["grouping"]:
        P(f"- Used for groups (trimmed to stay under {a.max_groups} groups): {', '.join(res['used'])}")
    for kind, ident, where in res["added"]:
        P(f"- {kind}: `{ident}` {('-> ' + where) if where else ''}")
    if not res["added"]:
        P("- Nothing new needed: existing traits were enough (or were added on an earlier run).")
    src = res["source"]
    if src["kind"] == "populace":
        P("\n## 2. Answered from real survey data (no AI)\n")
        P(f"- This question matches `{src['column']}` in POPULACE ({src['survey'].upper()}: \"{src['question']}\"). "
          f"Each simulated person gives the real answer of the survey respondent they were matched to.")
        P("- Real answer -> option: " + "; ".join(f"{k} -> {v if v else '(no match, left out)'}" for k, v in src["map"].items()))
        P(f"- {src['n_mapped']:,} of {src['n']:,} people had a usable answer; groups below only break the results down.\n")
    else:
        P(f"\n## 2. Tape on the wall\n")
        P(f"- {len(res['groups'])} groups; AI answers asked now: {ai.stats['groups_asked']}, reused from the saved tape: "
          f"{ai.stats['groups_from_tape']}; AI calls: {ai.stats['calls'] if a.backend != 'mock' else 'none (mock)'}.")
        pop_used = [g for g in res["used"] if g in know.pop_cols]
        if pop_used:
            P(f"- Groups use real survey answers from POPULACE: {', '.join(pop_used)}.")
    if real:
        P(f"- Group answers below are **updated with {real['n']} real answers** (saved in cache/survey_tape_data.json; "
          "the AI's own answers stay in survey_tape.json).")
    elif ai.stats["groups_from_real"]:
        P(f"- {ai.stats['groups_from_real']} groups use answers updated with real survey data from an earlier `--real` run.")
    if src["kind"] != "populace":
        P(f"- Each person drew from their group's answer spread, with personal variation (taste sd {a.taste_sd}).\n")
    P("## 3. Results\n")
    P("| Answer | Share | 95% range (sampling only) |")
    P("|---|---|---|")
    for o in opts:
        lo, hi = ci95(sh[o], n)
        P(f"| {o} | {pct(sh[o])} | {pct(lo)} - {pct(hi)} |")
    if q.get("ordered", True) and len(opts) >= 2:
        top = sum(sh[o] for o in opts[:max(1, len(opts) // 2)])
        P(f"\nTop half ({' + '.join(opts[:max(1, len(opts) // 2)])}): **{pct(top)}**.")
    idx = {i: (res["rows"][i][2]) for i, _, _ in res["answers"]}
    for t in res["used"]:
        P(f"\n**By {t}**\n")
        P("| " + t + " | n | " + " | ".join(opts) + " |")
        P("|---|---|" + "---|" * len(opts))
        seg = {}
        for i, gid, ans in res["answers"]:
            seg.setdefault(idx[i][t], []).append(ans)
        for v, xs in sorted(seg.items(), key=lambda kv: -len(kv[1])):
            c = {o: xs.count(o) / len(xs) for o in opts}
            P(f"| {v} | {len(xs):,} | " + " | ".join(pct(c[o]) for o in opts) + " |")
    if real:
        f = lambda x: "n/a" if x != x else pct(x)
        P("\n## 4. Real answers: what they changed\n")
        P(f"{real['n']} real answers: {real['fit']} used to update, {real['hold']} kept back for the check; "
          "the final saved update uses all of them.\n")
        P("**Overall: AI only vs real vs after update**\n")
        P("| Answer | AI only | Real answers | After update |")
        P("|---|---|---|---|")
        for o in opts:
            P(f"| {o} | {pct(real['ai_shares'][o])} | {pct(real['real_shares'][o])} | {pct(sh[o])} |")
        if real["tw"]:
            P("\n**Trait mix updated from real trait answers**\n")
            P("| Trait | Value | AI mix | Real | Updated | Written to |")
            P("|---|---|---|---|---|---|")
            for t in real["tw"]:
                for v in t["target"]:
                    P(f"| {t['attr']} (n={t['n']}) | {v} | {pct(t['prior'][v])} | {pct(t['real'][v])} | "
                      f"{pct(t['target'][v])} | {Path(t['written']).name if t['written'] else 'not written: hand-written schema, edit by hand'} |")
        info = real["info"]
        P(f"\n**Group answers:** {info['exact_groups']} groups updated directly by {info['exact_rows']} real respondents "
          f"who matched them exactly; " + (f"all groups raked to match real answers by {', '.join(info['nudge_traits'])}."
                                           if info["nudge_traits"] else
                                           "no trait columns matched the grouping, so all groups were raked to the overall real answer mix."))
        b, af, bs = real["before"], real["after"], real["base"]
        if b:
            P(f"\n**Check on {b['n']} held-back real answers** (share of answers that would have to move to match; lower is better)\n")
            P("| | Overall | By segment |")
            P("|---|---|---|")
            P(f"| AI only | {f(b['overall'])} | {f(b['segment'])} |")
            P(f"| After update | {f(af['overall'])} | {f(af['segment'])} |")
            P(f"| Baseline: just the other real answers | {f(bs.get('overall', float('nan')))} | {f(bs.get('segment', float('nan')))} |")
            P(f"\nWith {b['n']} held-back answers, differences under about {pct(1.0 / max(1, b['n']) ** 0.5)} can be noise. "
              "The update should beat 'AI only'; beating the baseline shows the simulation adds something over "
              "the real answers alone.")
        else:
            P("\nNo answers held back (`--holdout 0`), so there is no check.")
    P("\n## Caveats\n")
    if src["kind"] == "populace":
        P(f"- The answers are real survey answers ({src['survey'].upper()}), given by the look-alike respondent each "
          "person was matched to. The 95% range covers sampling only.")
        P("- Breakdowns by traits from a *different* survey are linked only through demographics (and through "
          "`link_populace.py`, if you ran it), so they can understate real differences.")
        P("- If your wording differs from the original question, people may answer it differently.")
    else:
        P("- The answers come from the AI's picture of each group (here: "
          + ("a rule-based pretend AI" if a.backend == "mock" else a.model)
          + "), not from real people. The 95% range covers sampling only, not whether the AI is right.")
        P("- Grouping makes it cheap, not true: differences inside a group are lost. Check with a small real survey (`--real`).")
        P("- Real survey answers lean toward engaged users who chose to answer; weigh that when reading updated results.")
        P("- History-based traits come from the simulated weeks, so they are as good as the simulation's calibration.")

    out = Path(a.run_dir) / "surveys"
    out.mkdir(parents=True, exist_ok=True)
    name = q.get("name", "survey")
    (out / f"{name}.md").write_text("\n".join(L) + "\n")
    with open(out / f"{name}_answers.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["user_id", "persona_id", "group"] + res["used"] + ["answer"])
        for i, gid, ans in res["answers"]:
            uid, pid, vals = res["rows"][i]
            w.writerow([uid, pid, gid] + [vals[t] for t in res["used"]] + [ans])
    with open(out / f"{name}_groups.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "people", "description", "source"] + opts)
        for key, members in sorted(res["groups"].items(), key=lambda kv: -len(kv[1])):
            gid = res["gids"][key]
            d = res["dist"].get(gid, {})
            src = ("populace" if res["source"]["kind"] == "populace" else
                   "ai+real" if (real or res["keys"][gid] in ai.tape_data) else "ai")
            w.writerow([gid, len(members), res["descs"][gid], src] + [d.get(o, "") for o in opts])
    print("\n" + "\n".join(L))
    print(f"\nwrote {out / (name + '.md')}, {name}_answers.csv, {name}_groups.csv")


if __name__ == "__main__":
    main()
