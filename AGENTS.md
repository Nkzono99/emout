# emout 開発ガイド

やりとりは日本語（ユーザーが英語で話しかけたときだけ英語）。コード・コミットメッセージ・docstring は英語。

agent 向けの入口はこの `AGENTS.md`。`CLAUDE.md` は `@AGENTS.md` の 1 行だけで、Claude Code はそこからこの file を読む。書き足すのは `AGENTS.md` にする。

## プロジェクト概要

`emout` は EMSES シミュレーション出力（`*.h5`, `plasma.inp`, `plasma.toml`）を Python で読み込み・解析・可視化するライブラリ。公開入口は `emout.Emout`。

| 場所 | 役割 |
|------|------|
| `emout/core/facade.py`, `emout/core/io/` | I/O & Facade |
| `emout/core/data/` | データモデル |
| `emout/core/live.py` | 計算中のデータの受け取り（`LiveData`・`LiveApp`、CoToCoA 経由。任意の依存） |
| `emout/plot/` (`surface_cut/` 含む) | 可視化・メッシュ境界描画 |
| `emout/core/boundaries/` | MPIEMSES finbound 境界モデル |
| `emout/utils/emsesinp.py`, `emout/utils/units.py` | 入力パラメータ・単位系 |
| `emout/distributed/` | リモート実行 (Dask, 共有セッション) |
| `emout/core/backtrace/` | バックトレース (実験的) |
| `plugins/emout-context/` | 利用者に配る agent plugin（skill と、README・ユーザーガイドの写し `references/`） |

## セットアップ & テスト

```bash
pip install -e ".[dev]"   # 開発インストール (pytest, ruff, pre-commit)
pre-commit install        # git commit 時に ruff lint+format を自動実行
pytest -q                 # 全テスト
```

テストベースライン: 2211 passed, 2 skipped（2026-12-31 確認。skip は IPython が無い環境での `gifplot(action='to_html')` の 2 件で、optional 依存の有無で数が変わる）。テストを足したらこの数を直す。全件が通る状態なので `--ignore` は使わず、落ちたらコードかテストを直す。境界・surface_cut だけを触ったときの速い確認は `pytest tests/test_boundaries.py tests/plot/test_surface_cut_mesh.py -q`。

commit 前に `ruff check emout/ tests/` と `ruff format --check emout/ tests/` を通す（pre-commit が同じ ruff を走らせる。CI が走らせるのは pytest だけ）。optional 依存（IPython、`vdist-solver-fortran`、`cotocoa`、Python 3.9 での Dask）に関わる変更では、未導入でも import が壊れないことを確かめる。

Python は 3.9 以上（Dask のリモート実行は 3.10 以上）。この開発機（KUDPC）の system `python3` は 3.6 で使えないので、venv（`.venv/` は gitignore 済み）の Python で実行する。

## ドメインルール

後方互換・軸順序・単位変換・ドキュメント管理のルールは `.claude/rules/` にある。Claude Code は毎セッション自動で読み込む。Codex など自動で読み込まない agent は、該当する作業の前に開いて読む。

| file | 読むとき |
|------|---------|
| `backward-compat.md` | 公開 API・メソッド・属性を変える、消すとき。利用者の既存コードが壊れるので、3 つの中で最も優先する |
| `data-conventions.md` | 配列の軸順序、ファイル命名、単位変換、f90nml の疎配列を扱うとき |
| `doc-pairs.md` | README・guide など日英ペアの文書を編集するとき |

## MPIEMSES 外部資料

境界 (`data.boundaries`) を触るときは、simulator 側の仕様を次で確かめる（文書より Fortran ソースが正）。

- `/home/b/b36291/large0/Github/MPIEMSES3D/docs/Parameters.md` — `boundary_types` パラメータ一覧
- `/home/b/b36291/large0/Github/MPIEMSES3D/src/physics/collision/surfaces.F90` / `objects.F90` — Fortran 実装

## 用意済みツール

skill は `.claude/skills/<name>/SKILL.md`、agent は `.claude/agents/<name>.md`。Claude Code は自動で見つける。ほかの agent は該当する作業の前にその file を読む。

| 種類 | 名前 | いつ使うか |
|------|------|-----------|
| skill | `address-issue` | GitHub issue を長期運用の観点で対応するとき |
| skill | `add-mesh-surface` | `mesh.py` に新メッシュクラスを追加するとき |
| skill | `add-boundary` | `boundaries/` に新境界型を追加するとき |
| skill | `docs` | README / guide を ja/en ペアで更新・新設するとき |
| skill | `release` | バージョンを上げてリリースするとき |
| skill | `harness-improve` | この harness 自体を改善するとき |
| agent | `finbound-investigator` | MPIEMSES3D のパラメータ仕様を Fortran ソースから調査するとき |

## CLI

`emout server start/stop/status` — Dask スケジューラ管理。`~/.emout/server.json` に接続情報を保存。ほかの subcommand（`inspect`、`jupyter`、`codex` / `claude` の plugin 導入など）は `emout --help`。
