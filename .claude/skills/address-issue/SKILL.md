---
name: address-issue
description: Handle incoming emout GitHub issues end to end with durable fixes. Use when the user asks to respond to, investigate, implement, or close an emout issue, especially when they want long-term operation improvements rather than a short-term patch.
---

# address-issue

Turn an incoming issue into a maintainable repo change: beyond removing the symptom, update the code, docs, plugin references, and harness context that would let the same confusion recur.

If no issue number or URL is given, inspect the open issues and pick the only clear candidate; otherwise ask.

## Where the fix belongs

Trace the issue to the code first (docstrings can lag behavior), then classify the change:

- **Code bug:** fix the implementation, add a focused regression test, then update docs if user-visible behavior changes.
- **Documentation gap:** update the canonical guide pair (`docs` skill) and any README or agent-facing guide that repeats the same convention.
- **Plugin context gap:** update `plugins/emout-context` source files, not the installed cache under `~/.codex/plugins/cache` or `~/.claude/plugins/cache`; the cache is an output, and edits there are temporary debugging only. `plugins/emout-context/references/` holds copies of the root README and guides: edit the root doc, then copy it over (`.claude/rules/doc-pairs.md`). Update a plugin skill's `Context Sources` when it could otherwise miss the relevant guide, and the plugin's skill and reference lists (`plugins/emout-context/README*.md`, `docs/skills-guide*.md`) when coverage changes.
- **Harness/process gap:** add or update a `.claude/skills/*` or `.claude/rules/*` entry only when the pattern is likely to recur. Project-wide notes go in `AGENTS.md`.

When an issue suggests a convenience API, first decide whether the current behavior is a stable contract (`.claude/rules/backward-compat.md`). If changing it risks existing users, document the contract now and leave a clearly scoped future enhancement for an opt-in API.

Propagate the same convention to every user-facing surface that can produce the same confusion.

## Validate

- Docs: `cd docs && sphinx-build -n -b html -q --keep-going source /tmp/emout-docs-build`
- Python: the targeted test file first, then the full suite (`pytest -q`; baseline in `AGENTS.md`), and `ruff check` / `ruff format --check` on the touched code.
- Skills: `python3 /home/b/b36291/.codex/skills/.system/skill-creator/scripts/quick_validate.py <skill-dir>` for any new or updated skill.

If a check cannot run because an optional dependency is missing, say so in the report and run the closest substitute.

## GitHub

Do not close or comment on the GitHub issue unless the user asked for that action. A posted comment says what changed, what was validated, and any remaining risk.
