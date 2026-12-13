---
name: harness-improve
description: Audit and improve the emout repository's agent harness — AGENTS.md (CLAUDE.md imports it), .claude/rules/*, .claude/skills/*, .claude/agents/*, .claude/settings.json. Includes itself in scope. Use when harness instructions drift from project reality, when you notice repeated friction, or when the user passes a reference repo/URL to compare against.
---

# harness-improve

Keep the repository's agent harness in step with the project.

The harness spans:

- `AGENTS.md` — slim project overview, read by Codex and, through the one-line import `@AGENTS.md` in `CLAUDE.md`, by Claude Code
- `.claude/rules/` — domain rules. Claude Code loads them every session; other agents are pointed to them from `AGENTS.md`
- `.claude/skills/` — project-local skills (including this one)
- `.claude/agents/` — project-local subagents
- `.claude/settings.json` — shared permissions baseline

`plugins/emout-context/skills/` is not part of the harness. Those skills ship to users, so an edit there changes how agents behave in other people's projects after the next plugin update: keep what each skill does unless the change is the point of the task.

## Design principles

1. **`AGENTS.md` is a landing page, not a manual.** Keep it under 80 lines. Domain rules go in `.claude/rules/`, recipes go in skills.
2. **`.claude/rules/` for always-on constraints.** Each file has an `<important if="...">` scope so the reader knows when it applies. Because only Claude Code auto-loads them, `AGENTS.md` lists each rule file with when to read it.
3. **A skill's `description` decides whether it loads.** Say when to use it, in the words a user would type, and what it does. Record the mistakes people actually made in a Gotchas / Common mistakes section.
4. **Settings enforce; instructions advise.** Deterministic behavior (permissions, attribution) goes in `settings.json`, not `AGENTS.md`.
5. **Don't write what the code already says.** File paths, class names, and API surface are derivable from the repo. Work logs belong in git history.

## Procedure

- **Inventory.** Read every harness file and `git log --oneline -20`.
- **Truth check.** Verify the claims an agent would act on: file paths, helper and class names quoted in skills, the test baseline, commands and flags, MPIEMSES3D external paths. A mismatch is a harness bug; a stale skill that misleads is worse than no skill.
- **Capture new patterns.** If the session introduced a recurring pattern, decide where it belongs:
  - `.claude/rules/` — always-on constraint (e.g. backward compat, doc pairs)
  - a skill — repeatable recipe long enough that inlining would dilute `AGENTS.md`
  - an agent — heavyweight research deserving its own context window
  - `settings.json` — deterministic, tool-mediated rule

  If a pattern fired exactly once, wait for the second occurrence. If the user supplied an external reference, adopt only the patterns that match a real friction point in this repo.
- **Prune.** Fix broken claims, delete stale content, merge duplicates.
- **Audit this file too.** Is any step redundant or missing? Is it still under ~120 lines?
- **Report.** Compact summary of changes, grouped by file. Call out anything deferred.

## Invariants

- `CLAUDE.md` contains only `@AGENTS.md`. Edit `AGENTS.md`; do not turn `CLAUDE.md` back into a copy (the two copies had to be kept identical by hand).
- Rules files use `<important if="...">` tags for scoping.
- Skill frontmatter has `name` and `description` only; other clients reject unknown keys.
- `settings.json` edits must pass `python -c "import json; json.load(open('.claude/settings.json'))"`.

## Non-goals

- Rewriting project code to match the harness.
- Adding CI or git hooks.
- Importing patterns wholesale from other repos.
