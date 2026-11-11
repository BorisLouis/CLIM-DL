# CLAUDE.md

All agent instructions for this repository are in AGENTS.md (shared with Codex and other agents).

@AGENTS.md

Claude Code specifics:
- The gate-report skill lives in `.agents/skills/clim-gate-report/`. If it isn't picked up, symlink it:
  `mkdir -p .claude/skills && ln -s ../../.agents/skills/clim-gate-report .claude/skills/clim-gate-report`
- Use plan mode at the start of each step; keep subagent use for wide read-only searches only.
