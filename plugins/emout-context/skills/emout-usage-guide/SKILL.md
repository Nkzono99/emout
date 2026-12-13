---
name: emout-usage-guide
description: Guide emout users through loading EMSES outputs, accessing variables, slicing grid data, reading parameters, and applying SI unit conversion. Use when the user asks how to use emout, how to load an output directory, how to access EMSES variables, how to slice data, how to inspect input parameters, or how to convert between EMSES and SI units. emout の使い方、出力の読み込み、変数の取り出し、スライス、入力パラメータの参照、単位変換を聞かれたときに使う。
---

## Response Language

- Respond in the user's language.
- If the request mixes languages, use the main natural language of the request.
- Keep code identifiers, filenames, commands, EMSES variable names, and parameter names unchanged.
- If language is unclear, default to Japanese.

## Context Sources

- Bundled references: `../../references/README.md`, `../../references/README.en.md`, `../../references/quickstart.ja.md`, `../../references/quickstart.md`, `../../references/inp.ja.md`, `../../references/inp.md`, `../../references/units.ja.md`, `../../references/units.md`.
- Related bundled references only when relevant: `../../references/backtrace.ja.md`, `../../references/backtrace.md`, `../../references/plotting.ja.md`, `../../references/plotting.md`, `../../references/distributed.ja.md`, `../../references/distributed.md`.
- Bundled docs: `../../docs/library-context.md`, `../../docs/library-context.en.md`, `../../docs/usage-workflows.md`, `../../docs/usage-workflows.en.md`, `../../docs/skills-guide.md`, `../../docs/skills-guide.en.md`, `../../docs/article-publication.md`, `../../docs/article-publication.en.md`.
- Repo root docs only when the full checkout is available and may be newer.
- User-provided output path, input file, target quantity, and current analysis code.

## Workflow

- Identify whether the user has an output directory, an input file only, or both separately.
- Start from `import emout` and `data = emout.Emout("output_dir")` unless the user needs appended output or separated input/output paths.
- State that grid data slicing axis order is `(t, z, y, x)` whenever indexing appears.
- For appended-series statistics, use `time_series(..., skip_overlap=True)` to match indexing and len(); the default retains duplicate join frames.
- For spatial means of time selections that will be sliced or plotted, use `mean(axis=..., keep_metadata=True)` and consult the plotting reference for retained axes and memory use.
- Map requested physical quantities to common attributes such as `phisp`, `nd1p`, `j1x`, `j1xy`, `j1xyz`, `icur`, `ocur`, and `pbody`.
- Check whether SI conversion is supported by input metadata before recommending `val_si`.
- For backtrace usage, state that input positions, velocities, `dt`, and probability-grid axes are EMSES units; convert SI values before calling the APIs.
- Prefer small examples that slice before loading large arrays.
- If the user asks about article record/replay, public data, or reproducible figure bundles, use or defer to `emout-article-publication`.
- Point to plotting, animation, boundary, backtrace, or distributed guides only when they are relevant to the request.

## Output

Use the response language and translate headings when appropriate:

```text
## 最小コード
...

## 軸順序と単位
...

## 次に確認すること
...
```

Keep examples short and adapt paths, variable names, and slice indices to the user's data.
