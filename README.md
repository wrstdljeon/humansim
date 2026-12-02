# humansim: config-driven human behavior simulator

A discrete-event, **semi-Markov** simulation of a population's daily life.
Each user is always doing exactly one action. When its dwell time runs out,
it picks the next action with a probability and samples a new dwell time from
**its own** mean/sd for that action.

```
every user:  [action A] --dwell ~ LogNormal(user.mean[A], user.sd[A])--> choose next B --> [action B] ...
P(next = B | now = A, hour, weekday) ∝
      w[B] · user.pref[B] · timeOfDay[B](hour − user.chronotype_shift) · weekend[B]
    · circadian(hour) · affinity[cat(A)][cat(B)] · next_boost[A→B]
    · (cooldown OK) · (allowed in current context)
```

## Quick start

```bash
conda create -n humansim python=3.11 -y && conda activate humansim
pip install -r requirements.txt
python run.py --validate            # check config
python run.py                       # 1000 users x 14 days (~6 s)
python run.py --users 5000 --days 30 --no-events
python run.py --population output/population.json --days 7   # continue evolving the same users
# LLM-compiled personas: set personas.compiler: anthropic in config/simulation.yaml
```

Outputs in `output/`:

| file | what |
|---|---|
| `events.csv` | one row per action: user, archetype, action, category, start, end, dwell |
| `population.json` | every user's inherited actions + personal mean/sd/pref (the evolving state) |
| `summary.md` | hours/day by category × archetype, sanity checks, hourly heatmap, transitions, apps, trends |
| `category_hours_by_archetype.csv`, `weekday_hourly_category_share.csv`, `trend_log.csv` | data behind the summary |

## Config files

| file | purpose |
|---|---|
| `config/actions.yaml` | **the catalog**: 112 actions, 17 categories, time-of-day profiles |
| `config/transitions.yaml` | category affinity matrix, circadian damping, contexts (e.g. `away_at_work`) |
| `config/archetypes.yaml` | user templates: which actions are inherited, adoption probs, prefs, dwell multipliers, chronotype |
| `config/simulation.yaml` | run size, dates, **trends** (new behaviors spreading over time) |
| `config/user_overrides.yaml` | hand-edit individual users (add/remove actions, set dwell/pref) |
| `config/persona_schema.yaml` | 537-attribute persona schema with dependency rules |

### Add a new behavior (e.g. a new popular app)

**Option A: it exists from now on.** Add one line to `actions.yaml`:
```yaml
- {id: app_vr_fitness, cat: exercise, mean: 25, sd: 10, profile: evening, cooldown: 1200, optional: true, tags: [app, fitness]}
```
New populations roll adoption for it. When you continue a saved population with
`--population`, every existing user gets an inheritance decision for the new
action. Users keep everything else.

**Option B: it launches and spreads.** Add a trend in `simulation.yaml`
(Bass diffusion: `daily_prob = p[archetype] + q × adopter_share`):
```yaml
- id: loop_app_launch
  type: adoption
  launch_day: 3
  action: {id: app_loop, cat: phone_apps, mean: 16, sd: 12, profile: evening, optional: true, tags: [app, short_video]}
  p: {default: 0.004, college_student: 0.03}
  q: 0.25
  substitutes: {app_tiktok: 0.6}    # adopters use TikTok less
  abandon_per_day: 0.01
```
Use `type: drift` to grow or shrink an existing habit (`daily_factor: 1.03`).

### How a user inherits actions
1. Every action in an included category that is not `optional` is inherited.
2. Optional actions are rolled once per **group** (e.g. `pet` → `pet_care` + `dog_walk` together),
   using the archetype's `optional` probability (matched by action id, then group, then tag, then default).
3. The user's mean, sd and pref are sampled around the catalog baseline × archetype multipliers × personal lognormal noise.
4. Everything is saved in `population.json` and keeps changing (trend adoption, abandonment, drift, new catalog actions).

## Design choices
- **Lognormal dwell, not normal.** Durations are positive and right-skewed. A normal distribution gives negative dwell times.
- **Factored transitions, not an N×N table.** 112 actions would need 12,544 hand-set probabilities.
  Here a new action needs one line, and specific sequences (cook → dinner, bedtime → sleep) are boosted with `next:`.
- **Cooldowns** stop "three lunches a day". **Contexts** stop "Netflix at the office".
- **Chronotype shift** per user (students later, retirees earlier) without separate profiles.

## Personas: 537-attribute schema → per-user dwell times and actions

`persona_source: schema` (default) in `config/simulation.yaml`:

1. **Sample personas** from `config/persona_schema.yaml`. It has 537 attributes in 19 groups: demographics, household,
   work, daily rhythm, health/energy, Big Five, tech and media, money, social, leisure, plus generated families:
   - `freq_<action>`: how often they do each catalog action (112)
   - `sesslen_<action>`: session length vs most people (112)
   - `daypart_<category>`: preferred time of day (17)
   - `interest_<topic>` (129), `value_<x>` (20), `facet_<big-five facet>` (30), `skill_<digital skill>` (20)

   The families grow automatically: add an action to `actions.yaml` and every persona gets `freq_` and `sesslen_` attributes for it.
   Sampling follows dependency rules (`depends:` multipliers, like a small Bayesian network), so a 78-year-old is
   usually retired, rarely uses TikTok, and has no school drop-off.
2. **Compile each persona** into a behavior profile: archetype (routine skeleton), chronotype shift, which actions they
   inherit or never do, category preference and dwell multipliers, and per-action dwell mean/sd overrides.
   - `compiler: mock`: transparent rules (free, offline). `freq_` → adoption and preference, `sesslen_` → dwell.
   - `compiler: anthropic`: Claude reads the persona and decides. One call per persona, cached in `cache/`,
     with the catalog prompt-cached. Output is validated and clamped (no excluding sleep or meals, dwell stays within ¼×–4× of baseline).
     A `budget_usd` guard refuses to start if the estimate is higher. `pip install anthropic` and set `ANTHROPIC_API_KEY`.
3. Simulate as before. `output/personas.jsonl` holds every persona plus its compiled profile.

Estimated LLM compile cost: about $0.009 per persona with Haiku 4.5 (about $9k per 1M), or about $0.027 with Sonnet 4.6.
For large runs, compile a representative sample and reuse profiles.

`persona_source: folder` + `personas.dataset_dir` loads `persona_*.yaml` files (e.g. MatrAIx personas) instead.
`persona_source: archetype` is the original archetype-only sampler.

## A/B experiments (offers with item traits)

```bash
python run_experiment.py                                                     # Jenny: book at $5 vs $7
python run_experiment.py --experiment config/experiments/book_ab_population.yaml   # 4 arms x 1,000 people
python run_experiment.py --experiment config/experiments/my_test.yaml --replicates 500
```

**How it works.** People live their simulated days. When they start a phone, shopping or screen activity, the offer
may appear (`offer.show_prob`). Each time, they decide with `config/decisions.yaml`:

```
score = constant + persona effects + item effects + persona x item interactions
      + price term (log price vs reference, x price sensitivity) + time of day + personal taste
P(buy) = sigmoid(score / temperature)
```

Every arm sees the same people, days and random draws, so differences come from the item alone (paired
comparison, with a 95% confidence interval for the lift).

**Files**
- `config/items/book.yaml`: 33 book traits (format, condition, genre, author fame, series, recency, edition, signed,
  price, list price, discount badge, urgency, rating, reviews, bestseller badge, social proof, recommendation source,
  seller, shipping, delivery, returns, sustainability...) with allowed values and defaults.
- `config/decisions.yaml` → `book_purchase`: effect of each persona trait, each item trait, interactions
  (genre vs interests, used vs frugality, ebook vs screen time, audiobook vs podcasts, urgency vs impulse buyers,
  signed/first edition vs collectors...), price, time of day, personal taste, randomness.
- `config/experiments/*.yaml`: one file per experiment.

**Write your own experiment** (copy one of the examples):

```yaml
name: my_test
decision: book_purchase
days: 14
audience:
  persona: jenny.yaml                 # one persona, repeated over many runs ...
  # population: {n: 1000, filter: {reading_habit: [Weekly, Daily]}, fixed: {age_bracket: 25-34}}
replicates: 200                       # runs per arm (one persona); 1 is usual for a population
item: {format: Paperback, genre: Thriller, price: 12.99}   # base item; other traits use defaults
offer: {shown_during_categories: [phone_apps, shopping, media_screen], show_prob: 0.08, max_per_day: 1}
control: A
arms:                                 # any number; each lists only what differs from the base item
  A: {}
  B: {price: 9.99}
  C: {condition: Used - good, price: 7.99}
segments: [price_sensitivity, age_bracket]   # population only: results broken down by these
```

Output: `output/experiments/<name>.md` (arms, score breakdown for one persona, results, lift with 95% CI,
segments) and `<name>_offers.csv` (every offer shown, with its probability and outcome).

Notes: segment differences mix correlated traits (e.g. high price sensitivity goes with lower income and frugality).
All effect sizes are illustrative defaults; calibrate with real sales or A/B data before using results as forecasts.

## App rulebook: AI fills it once, real users fix it

One line: **let the AI fill in the rulebook once, then fix the rulebook using your real users.**

An app rulebook (`config/apps/caloriepeek.yaml`) holds every number for in-app behavior:
time on each screen, where people go next, opens per day and time of day,
retention, and the paywall decision. Each number carries `value`, a 90% `low`/`high`
range, and a `source` (`guess`, `llm` or `data`).

```bash
# 1) AI fills the rulebook once (mock = free pretend AI; anthropic = real Claude)
python llm_priors.py                                        # -> config/apps/caloriepeek.ai.yaml
python llm_priors.py --backend anthropic --samples 3        # ~17 plain questions x 3, about $0.30, cached
python llm_priors.py --known day7_retention=0.09 --known paid_by_day7=0.05   # check vs numbers you know

# 2) Fix it with real users (an event log CSV)
python make_fake_log.py                                     # no real data yet? a pretend log from a hidden rulebook
python calibrate.py --events data/fake_caloriepeek_events.csv --truth config/apps/demo_truth.yaml
python calibrate.py --events my_log.csv --whatif trial_days=5          # also answer a what-if
```

- **Step 1** asks in plain units ("out of 100 people on this screen, where do they go next?"),
  with a range, several samples per question, and converts the answers to numbers. Simulations
  read the saved file and never call the AI again. Re-running is free (cache/llm_priors.json).
- **Step 2** moves each number from the AI's value toward the data. The AI's range and
  `calibration.prior_weight` decide how much data it takes to override it. Then it checks
  itself honestly: it fits on older installs, predicts the newest ones, and compares with the
  AI-only rulebook and a "same as past users" baseline. Report: `output/calibration/<app>.md`.
- **Event log columns:** `device_id, timestamp, event, screen, source, price`.
  - `event` is one of `app_open`, `screen_view`, `purchased`, `app_background`.
  - `source` (paywall only) is `photo`, `settings` or `blocked`.
  - Screen names must match the rulebook.
- **Limits:**
  - Logs don't know who users are, so persona effects keep their AI values.
  - A price effect is only learned if the log contains more than one price, i.e. a real price test.
  - A what-if far from anything observed is still mostly the AI's guess.
  - The fake-data test is optimistic, because the fake truth uses the same model shape.

## Survey mode: ask the simulated population anything (tape on the wall)

```bash
python run.py                                                         # once: people with simulated history
python survey.py --question config/survey/questions/calorie_pro_price.yaml
python survey.py --ask "Do you trust AI calorie estimates?" --options "Completely|Mostly|A little|Not at all"
python survey.py --question ... --backend anthropic                   # real Claude (budget guard: --budget-usd)
python survey.py --question ... --real my_real_answers.csv            # compare with a small real survey
```

For every new question:

1. **Plan.** The AI decides what it needs to know about people:
   - existing traits;
   - new **generic** traits, added to the main persona (`config/persona_schema.generated.yaml`, loaded with
     `persona_schema.yaml` every time) or the main profile (`config/profile_features.yaml`);
   - new **narrow** traits, saved as subdomains (`config/persona_subdomains/`, `config/profile_subdomains/`)
     that the AI can pick again for later questions.

   Profile features are computed from what people did in the simulation, never invented. Every addition is
   checked (valid values, known parents, known actions) and rejected with a reason if it's wrong.
2. **Fill.** New persona traits are drawn for everyone, consistent with what we already know about them.
3. **Group, ask once, spread.** People are sorted into up to `--max-groups` groups by the 3-5 traits that
   matter. The AI is asked once per group, "out of 100 like this, how many give each answer?", and the answers
   are saved in `cache/survey_tape.json`. Everyone then draws from their group's spread, plus personal variation.
4. **Report.** `output/surveys/<name>.md` shows the totals, each trait, what was added and where, and, with
   `--real`, the gap to real answers and correction factors. Also written: `_answers.csv` and `_groups.csv`.

Re-running a question costs nothing. A new question reuses traits and subdomains added before.
Machine-written files are plain YAML: review, edit or delete them freely.

### Using real survey answers (`--real`)

```bash
python survey.py --question config/survey/questions/calorie_pro_price.yaml --real all_real_answers.csv
```

The CSV has an `answer` column (one of the options) plus any trait columns you asked, e.g. `pays_for_apps`,
`price_sensitivity`. Always pass **all** real answers so far: every run starts again from the AI's own numbers,
so nothing is counted twice. Real answers update three things:

1. **Trait mix.** Traits the AI added (e.g. `pays_for_apps`) move toward the real mix. The AI's mix counts as
   `--trait-prior-weight` (default 30) pretend answers, and the change is written to the machine-written file.
   Traits in the hand-written `persona_schema.yaml` are reported, not edited.
2. **Group answers.** Groups are first **raked**: for each trait the CSV has, simulated answers by value (e.g.
   price sensitivity High) are pulled toward the real answers of people with that value (`--nudge-weight`,
   default 5). This also moves groups with no real respondents. Respondents who match a group exactly then
   update it directly, with the AI's answer counting as `--prior-weight` (default 10) pretend answers. The
   results are saved in `cache/survey_tape_data.json`, and later runs without `--real` use them. The AI's own
   answers stay in `survey_tape.json`.
3. **Check.** `--holdout` (default 0.2) keeps back part of the real answers. The report compares AI only,
   after the update, and a baseline that just uses the other real answers.

Tested on a fake survey with a hidden truth: the update cut the error on held-back answers from 19-26% to
10-19% with 40-80 answers, and to about 2% with 400. It roughly ties the "just use the real answers" baseline
for segments the real answers cover. The extra value is for groups and combinations with few or no
respondents, and for totals across your whole population.

## POPULACE: a synthetic US population from free public data

50,000 synthetic US adults. Each person has real Census demographics plus answers to
~70 questions on opinions, money, health and habits, borrowed from real survey respondents
who look like them. Built only from data that is free to use, including commercially.

| Source | What it adds | License |
|---|---|---|
| Census ACS PUMS 2024 | the people: age, sex, education, income, race/ethnicity, region, marital status, job, household | public domain |
| GSS 2018-2024 (NORC) | opinions and values: happiness, trust, politics, religion, spending priorities, confidence in institutions | free with citation |
| Fed SHED 2025 | money: managing financially, $400 emergency test, savings, BNPL, crypto, credit card, fraud/scam in the past year and whether the money came back, risk attitude, privacy concern | public domain |
| CDC NHANES 2021-23 | health habits: calories, BMI, sleep, sitting time, exercise, self-rated health | public domain |
| BLS ATUS 2021-24 | time use: minutes per day on sleep, work, screens, socializing, exercise, chores, childcare, shopping, travel; plus each person's real weekday and weekend diary (wake-up and bed time, when screen time peaks, when they shop) | public domain |
| BLS CE 2025 | spending: yearly household spending and shares (groceries, eating out, housing, transport, health, entertainment) | public domain |
| BLS CE Diary 2025 | one real week of purchases (`ced_`): days shopping, grocery days, items, weekly spend, eating-out share, weekend share | public domain |
| FINRA NFCS 2024 | scams (targeted in the past year, lost money), phone payments, financial-literacy quiz, risk willingness, money stress, interest in AI financial advice; matched on money satisfaction, savings, Buy Now Pay Later and banking | free download (FINRA Foundation) |
| Twin-2K-500 (2025) | whole people: Big Five personality, spending style, trust and fairness games, risk taking, values, dieting, vaccine choice; the same 2,058 people also answered party, ideology and church attendance | CC BY 4.0 |

```bash
python fetch_data.py          # ~1 GB into data/raw/ (skips files you already have)
python build_populace.py      # ~2 min -> data/populace/persons.parquet, codebook.yaml, report.md
```

**How it works (statistical matching, "hot deck").** Start from real Census people. For each
one, find survey respondents with the same age band, education, income band, sex and so on,
and borrow one respondent's answers, picked by survey weight. If no one matches on every key,
drop the least important key and try again (at least 5 candidates required). Each column
records how many keys matched (`match_*`).

- GSS core answers (happiness, politics, religion, etc.) come from one donor together, so
  they stay consistent with each other.
- GSS split-ballot questions (each asked to only part of the sample) are matched on the 2 core
  answers that best predict them, chosen automatically, plus demographics.
- SHED and NHANES are linked to GSS by **bridges**: similar questions asked in both surveys
  (satisfaction with finances / managing financially; self-rated health), compared as
  top, middle or bottom third within each survey.
- Twin-2K-500 people are matched on party, ideology and church attendance first (GSS asked the
  same), so their real links survive: ideology × valuing tradition 0.30 in Twin, 0.28 in POPULACE.
  The depression and symptom checklists in Twin are left out on purpose.

**Benchmarks (`fuse_bench.py`).** Can Claude guess how answers from two different surveys go
together? `python fuse_bench.py --backend anthropic` tests it on GSS split-ballot pairs;
`python fuse_bench.py --source twin --backend anthropic` tests it on 40 Twin-2K-500 pairs from
different topics (personality × politics, money × values ...), where the same people answered both,
so the true link is known. Reports: `output/fusion/bench.md` and `twin_bench.md`.

**Retro benchmark (`retro_bench.py`).** Hide one GSS year (2024), predict 40 of its questions from
2018-2022 five ways (last wave as-is, humansim re-weighting real past answers to today's people, AI
alone, humansim's AI per group, no information) and score each against what people really answered,
nationally and within each party. `python retro_bench.py --backend anthropic --budget-usd 3`; add
`--election output/surveys/<name>_answers.csv` to compare an election survey with the poll average in
`config/benchmarks/polls.yaml`. Report: `output/retro/retro_bench.md`.

**A/B benchmark (`ab_bench.py`): predicting what a change does.** Real, public randomized tests
(`config/benchmarks/ab_tests.yaml`): Cookie Cats (mobile game, first gate moved from level 30 to 40;
retention after 1 and 7 days) and the Hillstrom e-mail test (online retailer; men's vs women's
promotional e-mail vs none; site visits and purchases, split by 6 facts known before the test).
The treatment group is hidden and predicted three ways: *assume no change*, *AI alone* (description
only) and *humansim* (AI given the real control-group rate of each customer group). Main score:
effect error in points, plus whether the direction is right where the real effect is clear.
`python ab_bench.py --backend anthropic --budget-usd 2`. Report: `output/ab/ab_bench.md`.
Runs in blind mode by default (test names are not shown to the AI; `--named` shows them). Predictions that are missing are left out of every method's score, not counted as "no change". Caveat: famous datasets (the AI is asked whether it remembers them), and only two tests so far.

**Checking it (`report.md`).** Median difference between each survey's answer mix and the
populace's: about 2%. Links within a survey hold (politics × environment spending 0.32 → 0.25;
financial strain × $400 test 0.50 → 0.45; happiness × job satisfaction 0.21 → 0.21).

**Limits, honestly.**
- No one answered all four surveys. Links *across* surveys exist only through demographics
  and the two bridges, so the populace assumes, say, crypto ownership and political views are
  unrelated once age, income and education are known. Real links like that are lost.
- The bridges overstate how tightly finances (GSS ↔ SHED) and health (GSS ↔ NHANES) line up.
- Two split-ballot GSS questions are linked only through core answers and demographics
  (trust × fairness 0.35 → 0.09).
- Twin-2K-500 is an unweighted online panel of 2,058 people (more educated and liberal than the
  US); matching corrects the mix, but each Twin person is reused about 24 times.
- BLS blocks scripted downloads: open the ATUS (`atussum-0324.zip`, `atusact-0324.zip`) and CE
  (`intrvw25.zip`, `diary25.zip`) links printed by `python fetch_data.py` in a browser and save them
  into `data/raw/`. Without them the build skips those steps.
- GSS citation: Davern, Michael; Bautista, Rene; Freese, Jeremy; Herd, Pamela; and Morgan,
  Stephen L.; General Social Survey 1972-2024. NORC at the University of Chicago.

## Real web / app access (MatrAIx Playground bridge): OFF by default

`is_allow_agent_to_access_web_app: false` in `config/simulation.yaml`. With it off, everything is statistical and free.
When it's on, a sampled fraction (`agent_ui.sample_rate`, capped by `max_sessions`) of **trigger** actions
(e.g. `browse_shop_site`) is handed to a MatrAIx persona agent that operates a **real** browser or app:

1. humansim copies the MatrAIx task and appends "your current situation" (day, time, archetype, what the user did earlier) to `input/context.md`.
2. It links the user to a MatrAIx persona YAML (stable hash) and runs
   `uv run matraix run -a <agent> -m <model> --ak persona_path=... -p <task copy> --job-name ... --jobs-dir ...`.
3. It reads the agent's decision JSON and applies `effects` (preference multipliers) to that user's future behavior.
4. The sim clock is paused during the session. Dwell stays statistical unless `dwell_source: agent_wall_clock`.

Setup (one time, on your Mac):
```bash
git clone https://github.com/MatrAIx-ai/MatrAIx-Persona-8B ~/MatrAIx-Persona-8B
cd ~/MatrAIx-Persona-8B && uv venv --python 3.12 && uv pip install -e . -e packages/playground -e packages/harbor-langsmith -e packages/rewardkit
uv run matraix run -c configs/jobs/example-job-recipe/harbor-smoke-local.yaml   # Docker smoke test
export ANTHROPIC_API_KEY=...        # browser-use agent
export LLM_API_KEY=$ANTHROPIC_API_KEY   # if using persona-openhands-sdk (Playwright)
```
Then either set the switch in YAML, or for one run: `python run.py --allow-agent`.
Set `agent_ui.dry_run: true` to generate tasks and commands without running agents (no cost).
The output is written to `output/agent_sessions.jsonl` plus one folder per session.

Notes from the MatrAIx repo:
- **Web** tasks run in Docker against **live public URLs** (modes: Playwright, browser-use, Cocoa, screenshot CUA).
  Point a task at your own site or staging URL by copying a reference task and editing `input/context.md`.
- **macOS/iOS** app tasks run on **use.computer** (hosted, needs `USE_COMPUTER_API_KEY`, paid), not a local Xcode Simulator.
  Linux app tasks run in Docker.
- Each session is roughly 20–60 LLM steps, so keep `max_sessions` small (see cost section in the Google Doc).
- Only target your own products or test sites. Live third-party sites have terms of service and bot detection.

## Known limitations / next steps
1. **Uncalibrated.** Defaults are hand-set. Fit them to the American Time Use Survey (ATUS), which gives
   minutes/day by activity and hour by demographic group, and to app analytics or Screen Time data for apps.
   `summary.md` includes sanity checks (sleep, meals, work hours) for this.
2. **One activity at a time.** Real phone use overlaps with TV, commuting and eating, so phone time is under-counted.
   Next step: secondary-activity layer.
3. **No interaction between users.** Households, friends and messaging are independent. The event queue already
   supports cross-user events, so this is the natural next addition.
4. **Markov memory = current action + cooldowns.** Longer-range goals ("haven't exercised in 3 days") need state variables.
5. **LLM hook.** Only consequential decisions (e.g. trial-ending, paywall) are worth an LLM call. Route those
   through a policy like `des_persona_sim.py`'s `AnthropicPolicy`. Everything else stays statistical.

### Benchmark: can an LLM link two surveys? (`fuse_bench.py`)

Uses GSS pairs answered by the same people (e.g. trust × fairness). Each pair is split in half to fake
two separate surveys, the A × B table is rebuilt three ways, and compared with the truth:
`unrelated` (data only, what POPULACE does today), `llm` (the LLM gives the link, raking keeps every
demographic group's answer mixes as the surveys say), and `oracle` (the link from the real data: the best case).

```bash
python fuse_bench.py                                          # mock LLM: should equal "unrelated"
python fuse_bench.py --backend anthropic --budget-usd 3       # 40 pairs with Claude (cached)
python fuse_bench.py --backend anthropic --pairs all --budget-usd 20
```
Writes `output/fusion/bench.md` (summary + every pair) and `bench_pairs.csv`.

### POPULACE as humansim's people (`persona_source: populace`, the default)

`run.py` starts every simulated person from a POPULACE person (`data/populace/persons.parquet`).
`config/populace/persona_map.yaml` pins what POPULACE knows (age, sex, region, education, income,
relationship, household, children, job and hours, commute, sleep, exercise, risk tolerance, privacy
concern); every other persona attribute is sampled to fit. Each person keeps their real survey answers
(`personas.jsonl`, field `populace`). If the parquet is missing, `run.py` falls back to `schema`.

Survey mode then:
- **answers from real data** when the question was already asked in GSS / SHED / NHANES (no AI call;
  the report says which column and how answers were mapped), and
- **groups people by real answers** for new questions (e.g. a buy-now-pay-later question grouped by
  emergency savings `shed_EF1`), so the AI's group answers rest on real traits.

```bash
python run.py                                   # people come from POPULACE
python survey.py --ask "Can most people be trusted?" --options "most people can be trusted|can't be too careful|depends"
python survey.py --ask "Would you buy a phone with buy now pay later?" --options "Yes|No" --backend anthropic
```

### Real daily rhythm from time diaries (`atus_rhythms.npz`, `rhythm_check.py`)

The simulated history used to be circular: rules turned persona traits into events, and the profile
read the same traits back. Now each POPULACE person also carries the **real timestamped diaries** of
the real people they were matched to (one weekday, one weekend day, from `atusact-0324.zip`), and
the simulation shapes each person's hours around them: hours they were asleep get fewer actions,
hours with screen time get more phone and TV actions, and so on (`humansim/rhythm.py`). One diary day
is noisy, so it is blended with the average of all diaries (`simulation.yaml` `populace.rhythm.blend`).
The profile is then **part real, part simulated**: the rhythm and weekly purchases (`atus_`, `ced_`
answers) are real; what people do inside apps is simulated.

`rhythm_check.py` compares the simulation with **other** real people's diaries (not the simulated
people's own donors), by age group, weekday and weekend:

```bash
python run.py --users 2000 --days 14
python rhythm_check.py                     # writes output/rhythm_check.md
```

First result (2,000 people, 14 days; lower is better):

| | timing miss (when activities happen) | wake-up mix miss | screen-peak mix miss |
|---|---|---|---|
| old: chronotype rules | 20% | 22% | 22% |
| real diaries, blend 1.0 | 18% | 12% | 12% |
| **real diaries, blend 0.3 (default)** | **16%** | **10%** | **12%** |

The group averages were already close (the catalog's time-of-day patterns were reasonable), but people
now **differ from each other like real people do**: the spread of wake-up times and screen-time peaks
is about half as far from reality. Phone use isn't coded in ATUS, so phone apps follow free time
(screen, leisure, socializing) and aren't checked directly.

### Linking answers across surveys (`link_populace.py`)

Inside POPULACE, answers from different surveys come from different look-alike donors, so they are
unrelated once demographics are known (politics × crypto ≈ 0). `link_populace.py` asks Claude once per
pair in `config/populace/links.yaml` how the answers go together, blends weak links halfway back toward
"unrelated" (the rule `fuse_bench.py` measured), then re-deals whole donor answer sets among people with
the same age, education, sex and income. Each survey's own patterns and every demographic link stay
exactly as they were; only cross-survey links change. Bridges (finances, health) are kept.

```bash
python link_populace.py                                   # mock: links stay as they are (pipeline check)
python link_populace.py --backend anthropic --budget-usd 2   # ~33 pairs, cached
open data/populace/link_report.md                         # before / Claude / after for every pair
```
Writes the linked `persons.parquet` (the unlinked original is kept as `persons_unlinked.parquet`;
rerunning always starts from it). `build_populace.py` removes both, so link again after a rebuild.
