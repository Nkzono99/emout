---
name: docs
description: Update or create emout's bilingual (ja/en) documentation — README.{md,en.md} and docs/source/guide/*.{ja.md,md} — keeping the pairs in sync and reflecting recent code or API changes. Use when the user asks to write, rewrite, translate, polish, or extend any doc, to add a new guide page, or to surface a new feature in the documentation, and after a code or API change that the guides describe.
---

# docs

emout's user documentation is a set of Japanese/English pairs built with Sphinx + MyST. This skill records which side is the source, what must stay identical between the two sides, how the site is built and published, and the wiring a new guide page needs.

Sibling file, read when needed:

- [myst-links.md](myst-links.md) — cross-reference traps in MyST + Sphinx. Read before adding links between guides or when the build reports `myst.xref_missing`.

## Canonical side

Japanese is canonical across the repo, because emout's readers are mostly Japanese-speaking EMSES users. `.claude/rules/doc-pairs.md` lists the pairs and the current guide pages.

| Surface | Canonical | Mirror |
| --- | --- | --- |
| `docs/source/guide/*.ja.md` | Japanese | `docs/source/guide/*.md` |
| `README.md` | Japanese | `README.en.md` |
| `docs/source/index.rst` | Japanese | `docs/source/index.en.rst` |

Draft the Japanese version first: terminology, section order, tone and example selection are decided there. The English side mirrors the structure and reads as native English prose, not a literal translation. Touch both sides in the same commit.

An older rule had English as the reference (commit `067f1fe`). The guides written under it are structurally in sync, so they need no rewrite; new content and later updates follow the Japanese-canonical rule.

`plugins/emout-context/references/` holds copies of both READMEs and every guide file, shipped to users inside the agent plugin. After editing a README or a guide, copy the file over in the same commit (`cp`; there is no sync script).

## Bilingual rules

1. **Structure parity.** Same section count, heading levels and section order on both sides. Check: `diff <(grep '^#' guide/foo.md | sed 's/ .*//') <(grep '^#' guide/foo.ja.md | sed 's/ .*//')` is empty.
2. **Code blocks are identical; prose is translated.** Function calls, keyword arguments, shell commands, Python identifiers and EMSES parameter names (`phisp`, `nd1p`, `boundary_types`, `plasma.inp`, `remote_figure`, …) stay in English. Comments inside code blocks may be translated; keep them short so the blocks still diff line for line.
3. **Tables stay aligned.** Same column order, column count and row order; only description cells differ.
4. **Cross-links go to the same-language counterpart.** A link in `foo.ja.md` points at `other.ja.md`, not `other.md`.
5. **No half-translations.** An English paragraph does not stay inside `*.ja.md`; translate it or cut it from both sides.
6. **Version numbers, dates, file paths and numeric baselines are identical on both sides.**

Wording used across the guides (choose the Japanese first, then mirror):

- 「EMSES シミュレーション出力」 → "EMSES simulation output" (not "EMSES output data")
- 「グリッドデータ」 → "grid data" (not "field data")
- 「境界」 → "boundary" for finbound entries; 「境界メッシュ」 → "boundary mesh" for rendering
- 「リモート実行」 → "remote execution" for the Dask path
- `plasma.inp`, `plasma.toml`, `&ptcond`, `boundary_types` etc. in code font on both sides
- Where indexing appears, state the axis order: 「スライスの軸順序は `(t, z, y, x)`」 / "Axis order is `(t, z, y, x)`"

## Before writing

- **Code-driven update:** read the function body (defaults, exceptions), not only the docstring. Grep the symbol across `docs/source/guide/` and `README*.md` and update every place that describes the old behaviour; a missed mention is the most common failure of this workflow. Examples must run against the new signature.
- **Polish or translation sync:** read both language versions before editing, and diff the heading structure first so drift is fixed section by section. If the pairs had already drifted, resync them as a separate edit so the review stays readable.
- Reuse the terminology of the sibling guides.

Ask the user only when a judgement affects the public API surface (deprecate or remove?), when a substantial chunk of existing content would be deleted, or when a feature is experimental and its stability is not clear from the code.

When filling a page, write each section in Japanese and mirror it in English before moving to the next section, and paste code examples into both files unchanged. Translating a finished page afterwards loses the wording decisions made on the way.

## Build and publish

Dependencies: `pip install -r docs/requirements.txt` (CI also installs `pip install -e ".[distributed]"` so autodoc can import every module).

```bash
cd docs
sphinx-build -n -b html -q --keep-going source /tmp/emout-docs-build 2>&1 \
    | grep -iE "<file-you-touched>|myst\.xref_missing|local id not found"
```

The nitpicky build (`-n`) is warning-free on `main` (checked 2026-12-13), so any warning is from the current change; resolve it. Build into a directory outside the repo as above; `docs/build/` is an artifact and is not committed.

To check that cross-links resolved in the built HTML:

```bash
grep -oE 'href="[^"]*your-new-page\.html[^"]*"' \
    /tmp/emout-docs-build/guide/related-page.html | head
```

Publishing is automatic: `.github/workflows/docs.yaml` builds `docs/source` and deploys to GitHub Pages (<https://nkzono99.github.io/emout/>) on every push to `main` (it can also be started by hand through `workflow_dispatch`). Merging to `main` is therefore what publishes a doc change.

A clean build does not show that a reader can use the page. For a new page, or when an API description changed meaningfully (new keyword, return type, error mode), run a reader test: give a subagent only the Japanese guide file and three to five questions a first-time user would ask, and have it quote the guide for each answer. Fix whatever it got wrong, flagged as assumed knowledge, or had to infer from a code example.

## Adding a new guide page

1. Create `docs/source/guide/<name>.ja.md` and `docs/source/guide/<name>.md`, modelled on `backtrace.ja.md` / `backtrace.md`: introduction, requirements, いつ使うか, クイックスタート, one section per main API, リモート実行との連携, よくあるハマりどころ, 関連クラス. Fill the sections Japanese first, one section at a time.
2. Register the page in both toctrees: `guide/<name>.ja` in `docs/source/index.rst` and `guide/<name>` in `docs/source/index.en.rst`, at the same position.
3. Add `<name>` to `GUIDE_SLUGS` in `docs/source/_static/lang-switcher.js`. The language switcher and the sidebar language filter recognise only the slugs listed there; they pair `<name>.ja.html` with `<name>.html` by file name.
4. Add `<name>` to the guide list in `.claude/rules/doc-pairs.md`.
5. Add a row to the feature table in both READMEs. URLs: `https://nkzono99.github.io/emout/guide/<name>.ja.html` (README.md) and `https://nkzono99.github.io/emout/guide/<name>.html` (README.en.md). A guide missing from the table is not found by users.
6. Cross-link from one or two related guides, pair to pair (see [myst-links.md](myst-links.md)).
7. Copy both guide files and both READMEs to `plugins/emout-context/references/`, and add the new pair to the reference list in `plugins/emout-context/README.md` and `README.en.md`.
8. Build, then run the reader test (above) on the Japanese page, the one most readers open.
9. Run `pytest -q` if the documented feature also changed code.

## After a doc change that follows a code change

- Update the test baseline in `AGENTS.md` if the number of tests changed.
- Re-copy the touched READMEs and guides to `plugins/emout-context/references/`.
