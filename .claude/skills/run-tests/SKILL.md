---
name: run-tests
description: Run emout's full pytest baseline. Use whenever you need a clean signal that your changes did not introduce regressions.
---

# run-tests

```bash
python -m pytest tests/ -q
```

The suite is clean; no `--ignore` flags are needed. CI (`.github/workflows/tests.yaml`) runs the same suite on Python 3.9–3.12 with `MPLBACKEND=Agg`.

## Reading the result

- The expected baseline (confirmed 2026-12-13) is `2144 passed, 2 skipped`. The two skips are the `gifplot(action='to_html')` tests in `tests/distributed/test_remote_features.py`, which need IPython; with IPython installed they run. A failure, or a passed count lower than the baseline, is a regression.
- If you added tests, update the baseline number in `AGENTS.md` and in the line above.
- A failing test is fixed in the code or in the test, not hidden with `--ignore`: the baseline only means something while the whole suite runs.

## Narrower runs

- surface_cut / boundaries only:

  ```bash
  python -m pytest tests/test_boundaries.py tests/plot/test_surface_cut_mesh.py -q
  ```

- `Data3d`: add `tests/data/test_data.py`.
- For a tiny, localized change where the user asked for speed, the single relevant test file is enough. Run the full baseline before reporting a larger change as done.
