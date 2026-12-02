"""Bridge to the MatrAIx Playground (MIT) for real web / app sessions.

OFF by default. Enable with `is_allow_agent_to_access_web_app: true` in
simulation.yaml. When a user starts a *trigger* action (e.g. browse_shop_site),
a sampled fraction of those moments is handed to a MatrAIx persona agent that
operates a real browser (Docker) or app (use.computer for macOS/iOS):

  humansim state  --->  task copy with "your current situation" appended
                        + linked MatrAIx persona YAML
                  --->  uv run matraix run -a <agent> -m <model> --ak persona_path=...
                                           -p <task copy> --job-name ... --jobs-dir ...
                  <---  /app/output/<file>.json  (the agent's decision)
  outcome         --->  effects on the user's preferences (configurable)

Every other moment stays statistical, so cost scales with sessions, not users.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import zlib
from datetime import datetime, timedelta
from pathlib import Path

from .catalog import ConfigError

DAYNAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


class AgentBridge:
    def __init__(self, sim_cfg: dict, cat, rng, out_dir: Path):
        self.enabled = bool(sim_cfg.get("is_allow_agent_to_access_web_app", False))
        self.cfg = sim_cfg.get("agent_ui", {}) or {}
        self.cat, self.rng = cat, rng
        self.start_dt = datetime.fromisoformat(str(sim_cfg["start_date"]))
        self.out_dir = out_dir
        self.sessions: list[dict] = []
        self.triggers = {}
        if not self.enabled:
            return
        for aid, spec in (self.cfg.get("triggers") or {}).items():
            if aid not in cat.idx:
                raise ConfigError(f"agent_ui.triggers: unknown action '{aid}'")
            for req in ("task", "agent", "output_file"):
                if req not in spec:
                    raise ConfigError(f"agent_ui.triggers.{aid}: missing '{req}'")
            self.triggers[cat.idx[aid]] = dict(spec, action=aid)
        self.repo = Path(os.path.expanduser(self.cfg.get("matraix_repo", "~/MatrAIx-Persona-8B")))
        self.dry_run = bool(self.cfg.get("dry_run", False))
        self.max_sessions = int(self.cfg.get("max_sessions", 10))
        self.sample_rate = float(self.cfg.get("sample_rate", 0.02))
        self.model = self.cfg.get("model", "anthropic/claude-sonnet-4-6")
        self.timeout = float(self.cfg.get("session_timeout_sec", 1800))
        self.work = out_dir / "agent_sessions"
        self.work.mkdir(parents=True, exist_ok=True)
        if not self.dry_run:
            self.preflight()

    # ------------------------------------------------------------------
    def preflight(self):
        problems = []
        if not (self.repo / "pyproject.toml").exists():
            problems.append(f"MatrAIx repo not found at {self.repo} (git clone "
                            "https://github.com/MatrAIx-ai/MatrAIx-Persona-8B and run its install steps)")
        if shutil.which("uv") is None:
            problems.append("`uv` not on PATH (MatrAIx runs via `uv run matraix ...`)")
        if shutil.which("docker") is None:
            problems.append("`docker` not on PATH (needed for web and Linux app tasks)")
        if not any(os.environ.get(k) for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "LLM_API_KEY")):
            problems.append("no model API key in env (ANTHROPIC_API_KEY / OPENAI_API_KEY / LLM_API_KEY)")
        for spec in self.triggers.values():
            if "ios" in spec["task"] or "macos" in spec["task"]:
                if not os.environ.get("USE_COMPUTER_API_KEY"):
                    problems.append(f"{spec['task']}: macOS/iOS tasks run on use.computer "
                                    "and need USE_COMPUTER_API_KEY (paid hosted service)")
        if problems:
            raise ConfigError("agent bridge enabled but not ready:\n  - " + "\n  - ".join(problems)
                              + "\n(set agent_ui.dry_run: true to test without running agents)")

    def wants(self, u, i: int) -> bool:
        return (self.enabled and i in self.triggers
                and len(self.sessions) < self.max_sessions
                and self.rng.random() < self.sample_rate)

    # ------------------------------------------------------------------
    personas: dict = {}          # persona_id -> record (set by run.py)

    def persona_path(self, u) -> Path:
        """MatrAIx needs one of its own persona files. Pick one with the same age
        bracket (and gender if possible); the full humansim persona goes into the task text."""
        ds = self.repo / self.cfg.get("persona_dataset", "persona/datasets/matraix-persona-dev-sample")
        files = sorted(ds.glob("persona_*.yaml")) if ds.exists() else []
        if not files:
            return ds / "persona_0001.yaml"           # dry-run placeholder
        if not hasattr(self, "_mx"):
            import yaml
            self._mx = [(f, (yaml.safe_load(f.read_text()) or {}).get("dimensions", {})) for f in files]
        dims = (self.personas.get(u.persona_id) or {}).get("dimensions", {})
        age = {"75+": "75-84"}.get(dims.get("age_bracket"), dims.get("age_bracket"))
        sex = {"Woman": "Woman", "Man": "Man"}.get(dims.get("gender"))
        cands = [f for f, d in self._mx if d.get("age_bracket") == age and (not sex or d.get("gender_identity") == sex)] \
            or [f for f, d in self._mx if d.get("age_bracket") == age] or files
        return cands[zlib.crc32(u.uid.encode()) % len(cands)]

    def persona_text(self, u, max_items: int = 60) -> str:
        rec = self.personas.get(u.persona_id)
        if not rec:
            return ""
        from .persona_compiler import prompt_attributes
        items = [f"{k.replace('_', ' ')}: {v}" for k, v in prompt_attributes(rec).items()
                 if not k.startswith(("freq_", "facet_", "skill_"))][:max_items]
        return "\n\n## About you\n" + "\n".join(f"- {x}" for x in items) + "\n"

    def situation(self, u, t: float) -> str:
        now = self.start_dt + timedelta(minutes=t)
        recent = ", ".join(self.cat.ids[a] for a in u.recent[-6:]) or "(nothing yet)"
        return (f"\n\n## Your current situation\n"
                f"- It is {DAYNAMES[now.weekday()]} {now:%H:%M}.\n"
                f"- Your routine is that of {'an' if u.archetype[0] in 'aeiou' else 'a'} {u.archetype.replace('_', ' ')}.\n"
                f"- Earlier today you did: {recent}.\n"
                f"- Behave as you realistically would right now given this; "
                f"you may be tired, busy or distracted.\n")

    def run_session(self, u, i: int, t: float):
        spec = self.triggers[i]
        n = len(self.sessions) + 1
        sid = f"s{n:04d}_{u.uid}_{spec['action']}"
        sdir = self.work / sid
        src = (self.repo / spec["task"])
        task_copy = sdir / "task"
        rec = dict(session=sid, uid=u.uid, archetype=u.archetype, action=spec["action"],
                   sim_minute=round(t, 1), task=spec["task"], agent=spec["agent"], model=self.model)
        sdir.mkdir(parents=True, exist_ok=True)
        if src.exists():
            shutil.copytree(src, task_copy, dirs_exist_ok=True)
            ctx = task_copy / "input" / "context.md"
            if ctx.exists():
                ctx.write_text(ctx.read_text() + self.persona_text(u) + self.situation(u, t))
        else:
            (sdir / "situation.md").write_text(self.situation(u, t))
        cmd = ["uv", "run", "matraix", "run", "-a", spec["agent"], "-m", self.model,
               "--ak", f"persona_path={self.persona_path(u)}", "-p", str(task_copy),
               "--job-name", sid, "--jobs-dir", str(sdir / "jobs")]
        rec["command"] = " ".join(cmd)
        outcome, wall = None, None
        if self.dry_run:
            rec["status"] = "dry_run"
        else:
            t0 = time.time()
            try:
                p = subprocess.run(cmd, cwd=self.repo, capture_output=True, text=True, timeout=self.timeout)
                wall = time.time() - t0
                (sdir / "matraix_stdout.log").write_text(p.stdout + "\n" + p.stderr)
                hits = list((sdir / "jobs").rglob(spec["output_file"]))
                if hits:
                    outcome = json.loads(hits[0].read_text())
                    rec["status"] = "ok"
                else:
                    rec["status"] = f"no_output (exit {p.returncode})"
            except subprocess.TimeoutExpired:
                wall = self.timeout
                rec["status"] = "timeout"
            except Exception as e:                      # keep the sim alive
                rec["status"] = f"error: {e}"
        rec["outcome"] = outcome
        rec["wall_sec"] = round(wall, 1) if wall else None
        self.sessions.append(rec)
        with open(self.out_dir / "agent_sessions.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        return outcome, wall, rec

    def effects_for(self, i: int, outcome, status: str) -> dict:
        spec = self.triggers[i]
        eff = spec.get("effects") or {}
        if outcome is None:
            return {} if status == "dry_run" else eff.get("_failure", {})
        val = str(outcome.get(spec.get("outcome_field", "decision_outcome"), ""))
        return eff.get(val, eff.get("_default", {}))
