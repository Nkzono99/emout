---
name: emout-visualization-workflow
description: Design emout plots and animations and write or improve emout visualization scripts for EMSES outputs, covering 1D/2D plots, vector data, boundary overlays, gifplot animations, saving figures, and remote rendering of large outputs with remote_scope, remote_figure, and RemoteFigure. Use when the user asks how to plot or animate EMSES output with emout, compare fields, draw vector data, overlay boundaries, save figures, or render on an HPC compute node, and when they ask for a Python visualization script written from scratch or want an existing script extended with panels, quantities or animations or adapted to large outputs. For detailed PyVista 3D scenes prefer emout-pyvista-3d-visualization. emout でのプロットやアニメーションの描き方、可視化 script を作る・直す、ベクトル場、境界の重ね描き、図の保存、大きい出力を remote_figure で描く、を頼まれたときに使う。
---

If the user asks for detailed PyVista 3D scenes, boundary/trace overlays in one 3D view, screenshots/HTML export, or PyVista troubleshooting, prefer the `emout-pyvista-3d-visualization` skill.

Respond in the user's language (Japanese when unclear). Keep code identifiers, filenames, commands, EMSES variable names, and plot option names as written.

## Context Sources

- Bundled references: `../../references/quickstart.ja.md`, `../../references/quickstart.md`, `../../references/plotting.ja.md`, `../../references/plotting.md`, `../../references/pyvista.ja.md`, `../../references/pyvista.md`, `../../references/animation.ja.md`, `../../references/animation.md`, `../../references/article.ja.md`, `../../references/article.md`, `../../references/units.ja.md`, `../../references/units.md`, `../../references/boundaries.ja.md`, `../../references/boundaries.md`, `../../references/distributed.ja.md`, `../../references/distributed.md`, `../../references/backtrace.ja.md`, `../../references/backtrace.md`.
- Bundled docs: `../../docs/library-context.md`, `../../docs/library-context.en.md`, `../../docs/analysis-pitfalls.md`, `../../docs/analysis-pitfalls.en.md`, `../../docs/article-publication.md`, `../../docs/article-publication.en.md`.
- Repo root docs only when the full checkout is available and may be newer.

## Workflow

- Determine whether the requested view is 1D, 2D scalar, 2D vector, 3D scalar/vector, animation, or remote rendering, and turn the physical request into concrete emout attributes, slice indices, plot type, and output files.
- State and apply grid axis order `(t, z, y, x)`, and choose a slice that matches the requested physical plane.
- Prefer `plot()`, `cmap()`, and `contour()` for 1D/2D scalar data, and combined vector attributes such as `j1xy` or `j1xyz` for vectors.
- Use `mean(axis=..., keep_metadata=True)` for spatial means of time selections before plotting, and `coordinates="grid"` for Matplotlib iso-surfaces of cropped or strided Data3d. Legacy defaults retain the original behavior.
- Prefer slicing before `.val` / `.val_si` to avoid loading full 4D HDF5 data. Use `val_si` or SI-labeled plots only when unit conversion metadata is available.
- For dynamic ranges, consider `norm="log"` only when physically appropriate.
- For animations, use `gifplot()` and clarify whether output should be inline, GIF, HTML, or a saved file. For large data, prefer the remote `gifplot()` patterns from the distributed and animation references.
- Include boundary overlays (`data.boundaries` or individual meshes passed to the plotting API) only when the requested plot needs geometry context.
- For backtrace plots and scripts, convert SI positions/velocities/ranges to EMSES units before calling `get_backtrace()` or `get_probabilities()`; plots can still display SI axes with the default `use_si=True`.
- For PyVista 3D, use `plot3d()` in new code, reuse `plotter=plotter` for overlays, use `surfaces=data.boundaries` or `data.boundaries.plot3d()`, and prefer `show=False` plus `filename=` or `plotter.screenshot(...)` for batch output. PyVista is a regular emout dependency in emout 2.20.0+. Treat `plot_pyvista()` as a deprecated legacy alias when adapting existing scripts.
- For paper or publication data (article record/replay, reproducible bundles, `EMOUT_ARTICLE_*`, averaged public data), switch modes through environment variables instead of hard-coding them unless the user asks, and for averaged 3D surfaces prefer `data.phisp[-N:].mean().plot_surfaces(..., bounds=bounds)` so article mode records the averaged ROI. Prefer the `emout-article-publication` skill or consult `../../docs/article-publication.md` / `../../docs/article-publication.en.md` for the details.
- For large outputs and HPC, use this structure:
  - `emout server start ...` in the setup note, not inside the script unless explicitly requested.
  - `rdata = emout.Emout(args.output_dir).remote()`.
  - `with remote_scope():` around remote refs and repeated plotting.
  - `with remote_figure(savefilepath=args.output):` around matplotlib/emout plotting commands.
- `RemoteSession` is the shared Dask Actor used internally. User scripts use `Emout.remote()`, `remote_scope()`, `remote_figure()`, or `RemoteFigure`, not direct `RemoteSession` construction.
- Use `RemoteFigure().open()` / `.close()` only when adapting existing notebook/script code where adding a `with remote_figure():` block would be disruptive.

## Snippet or script

- By default answer with a focused snippet and the plotting plan; avoid long scripts unless the user asks for a complete one.
- For a complete script without an existing base, generate a runnable script with `argparse`, clear input/output paths, and conservative defaults. Skeleton for a remote-rendered figure:

  ```python
  import argparse

  import emout
  from emout.distributed import remote_figure, remote_scope


  def main():
      parser = argparse.ArgumentParser()
      parser.add_argument("output_dir")
      parser.add_argument("--output", default="phisp.png")
      args = parser.parse_args()

      rdata = emout.Emout(args.output_dir).remote()
      with remote_scope():
          ymid = int(rdata.inp.ny // 2)
          with remote_figure(savefilepath=args.output):
              rdata.phisp[-1, :, ymid, :].plot()


  if __name__ == "__main__":
      main()
  ```

- For an existing script, preserve the user's structure where practical and patch only the needed parts.
- Do not invent unavailable variable names; ask for an output listing if the target variable is ambiguous.

## Output

Use the response language and translate headings when appropriate. For a plotting question:

```text
## 可視化方針
...

## Python 例
...

## 注意点
...
```

For a new script:

````text
## 可視化 script
```python
...
```

## 実行方法
...

## 前提
...
````

For a change to an existing script, lead with the concrete changes and provide a patch-sized snippet or edited-file guidance.
