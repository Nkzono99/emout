---
name: release
description: Bump the version, tag, push, and create a GitHub release with structured release notes. Use when the user asks to release a new version, cut a release, or bump the version.
---

# release

Create a new release of emout. The steps run in this order: publishing the GitHub release uploads the package to PyPI, and a PyPI version cannot be replaced once uploaded.

## 1. Determine the new version

```bash
grep 'version' pyproject.toml | head -1
git log --oneline $(git describe --tags --abbrev=0)..HEAD
```

- **patch** (2.10.0 → 2.10.1): bug fixes only
- **minor** (2.10.0 → 2.11.0): new features, non-breaking
- **major** (2.10.0 → 3.0.0): breaking changes (API removal)

If the level is unclear, ask the user. Dropping a Python version (e.g. 3.8) is a breaking change, and whether it goes out as major or minor is the user's call, so ask.

## 2. Pre-flight checks

```bash
python -m pytest tests/ -q
ruff check emout/ tests/
ruff format --check emout/ tests/
```

All three must pass before going on; a released tag with broken tests is hard to undo.

## 3. Bump the version in both places

- `pyproject.toml` → `version = "X.Y.Z"`
- `docs/source/conf.py` → `release = "X.Y.Z"` (the Sphinx docs embed this string; it is the one that gets forgotten)

## 4. Commit, tag, push

Commit first so that the tag points at the version-bump commit.

```bash
git add pyproject.toml docs/source/conf.py
git commit -m "Bump version to X.Y.Z"
git tag vX.Y.Z
git push origin main --tags
```

## 5. Write release notes and create the GitHub release

```bash
# Commit log to work from
git log --oneline $(git describe --tags --abbrev=0)..HEAD

# Create release
gh release create vX.Y.Z --title "vX.Y.Z" --notes "$(cat <<'EOF'
...release notes here...
EOF
)"
```

### Release note format

```markdown
<!-- 1-2 sentence summary of the release in Japanese -->
境界モデルに円柱型を追加し、単位変換の不具合を修正したリリースです。

## Highlights
- `CylinderBoundary` を追加 (abc1234)
- `UnitTranslator` の逆変換精度の問題を修正 (def5678)

## New Features
- Add `CylinderBoundary` for finbound cylinder type (abc1234)

## Bug Fixes
- Fix reverse unit conversion precision loss (def5678)

## Changes
- Drop Python 3.8 support (1234567)

## Documentation
- Add boundaries guide (ja/en) (89abcde)

**Full Changelog**: https://github.com/Nkzono99/emout/compare/vPREV...vX.Y.Z
```

- **Summary**（冒頭）: 1-2 文の日本語。emout のユーザーは日本語話者が多いので英語にしない。非開発者にも伝わるように書く。
- **Highlights**: 最も重要な変更を 1〜3 個。ユーザーが最初に読み、「アップデートすべきか」を判断する場所なので空にしない。
- **Categories**: 次のうち該当するものだけ使う。
  - `New Features` — 新しいクラス・メソッド・CLI コマンド
  - `Bug Fixes` — 正しさに関する修正
  - `Changes` — 破壊的変更、依存関係変更、動作変更
  - `Documentation` — ドキュメント・翻訳の変更
  - `Infrastructure` — テスト・CI・リファクタリング。ユーザーに直接影響しなければ省いてよい
- **各エントリ**: 英語、動詞で始める（Add / Fix / Update / Remove / Drop）、末尾にコミットハッシュ短縮形 `(abc1234)`。PR があれば `#123` 形式で添える。
- **Full Changelog**: `compare/vPREV...vX.Y.Z` のリンクを末尾に付ける。

## 6. Verify

- Check the release page: `gh release view vX.Y.Z`
- Confirm the PyPI publish. `.github/workflows/python-publish.yml` runs on `release: published`, so `gh release create` starts it within a few seconds. A GitHub release can exist while the PyPI upload has failed, so run both checks before reporting the release as done:

  ```bash
  # The newest run should be vX.Y.Z / release / success
  gh run list --workflow=python-publish.yml --limit 3

  # Independent check against PyPI itself (uses the public JSON API)
  curl -sS https://pypi.org/pypi/emout/json \
    | python -c "import json,sys; d=json.load(sys.stdin); print('latest:', d['info']['version'])"
  ```

  If the run is still `in_progress`, wait and re-check. If it finishes `failure`, inspect it with `gh run view <run-id> --log`. Do not delete the tag to retry; fix forward with a new patch release.
- The push to `main` also rebuilds and deploys the docs site (`.github/workflows/docs.yaml`, GitHub Pages).
