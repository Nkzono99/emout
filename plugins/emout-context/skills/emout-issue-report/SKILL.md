---
name: emout-issue-report
description: Draft GitHub issues for emout from bug reports, tracebacks, questions, improvement requests, documentation gaps, and rough feedback about usability or analysis workflow friction, classified, sanitized, and with a minimal reproduction where one exists. Use when the user wants to report an emout bug, convert a traceback into a GitHub issue, send feedback to the emout maintainers (also without a polished reproduction yet), describe confusing behavior, ask a question in a form the maintainers can act on, or propose an improvement. emout のバグ報告、質問、改善要望、使いづらかった点や docs の不足の feedback を GitHub issue の本文にまとめたいときに使う。
---

The output is a GitHub Issue draft the user can paste, unless the user explicitly asks for another format.

Respond in the user's language unless the user asks for an English issue body (Japanese when unclear). Keep code identifiers, filenames, commands, EMSES variable names, traceback symbols, and API names as written.

## Context Sources

- Bundled references: `../../references/README.md`, `../../references/README.en.md`, `../../references/quickstart.ja.md`, `../../references/quickstart.md`, `../../references/plotting.ja.md`, `../../references/plotting.md`, `../../references/distributed.ja.md`, `../../references/distributed.md`, `../../references/backtrace.ja.md`, `../../references/backtrace.md`.
- Bundled docs: `../../docs/analysis-pitfalls.md`, `../../docs/analysis-pitfalls.en.md`, `../../docs/library-context.md`, `../../docs/library-context.en.md`.
- Repo root docs only when the full checkout is available and may be newer.

## Workflow

- Classify the request as one or more of: bug, question, usability issue, documentation gap, feature request, performance issue, remote execution issue, compatibility issue.
- Separate confirmed facts from interpretation and proposed fixes, and expected behavior from actual behavior.
- For bugs, collect the smallest useful reproduction: emout version, Python version, installation method, platform/HPC context, output file summary, input metadata snippet, script, and traceback.
- For remote execution, include `emout server status`, Python 3.10+ status, session name, whether `remote_scope()` / `remote_figure()` / `RemoteFigure` is used, and whether the issue happens locally.
- For visualization or script generation, include target variable, intended plane, axis order `(t, z, y, x)`, expected figure, actual figure, and whether SI conversion metadata exists.
- For backtrace, check whether `position`, `velocity`, `dt`, and `get_probabilities()` axes were given in EMSES units; result arrays remain in EMSES units while plot helpers convert displayed axes to SI by default when unit metadata exists.
- Sanitize personal paths, hostnames, job IDs, tokens, unpublished dataset names, and large raw logs.
- If the problem is likely MPIEMSES3D input or simulator behavior rather than emout, say so and suggest the MPIEMSES3D context plugin or repository.
- Ask for missing details only when the issue cannot be made actionable without them. Otherwise produce the draft, mark unknown fields as "未確認" / "Unknown", and list what would help after the draft.
- If the request is already a polished GitHub issue, keep its format and only sanitize or tighten it.

## Output

Use the response language and translate headings when appropriate. For a bug, the body carries Reproduction / Expected behavior / Actual behavior / Environment; for feedback or a request without a reproduction, Context / Impact / Evidence / Suggested direction.

```text
## 分類
- ...

## タイトル案
...

## Issue 本文
### Summary
...
### Reproduction（または Context / Impact）
...
### Expected behavior
...
### Actual behavior
...
### Environment
...
### Suggested direction / Additional context
...

## 投稿前チェック・追加であると良い情報
- ...
```

Keep the draft concise and actionable. Do not include raw private logs unless the user says they are sanitized.
