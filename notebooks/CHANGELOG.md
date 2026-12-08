# Notebook changelog

Each version is a new file `traffic_analytics_vN.ipynb`. Older versions are never overwritten or deleted.

## v1: full pipeline (based on `reference/kaggle_base.ipynb`)

Kept unchanged from kaggle_base: Part 0 path discovery (`_resolve`, `find_dir*`, `find_seq_dirs`), the tracker, counter, speed and MOT code, the Dhaka-AI loader and **split** (so restored Part A weights are evaluated on the same test images), YOLOv8s training settings, UA-DETRAC XML indexing with `rglob`, the MOG2 baseline, tracker tuning, and the evaluation logic. The earlier fixes are kept: own IoU matrix for motmetrics, `to_dict("records")`, `pd.to_numeric` after concat, deep Kaggle paths with a recursive fallback.

| Change | Why | Affects |
|---|---|---|
| `vs13_root` → `/kaggle/input/datasets/mmrminhaz/vs13-dataset` | Correct dataset name (base had `vs13-vehicle-speed`) | A4 |
| `RESTORE_FROM`: recursive search for `dhaka_best.pt`, a clear assert if the path or file is missing, Part A training skipped, outputs/configs/cache copied back | Reuse the Part A run that already passed (mAP 0.596) without spending GPU time again | A1, constraint |
| Restored ledger: real `dhaka_ai` entry used if present; otherwise charged at `dhaka_train_hours` with a printed WARNING and a note in `train_ledger_notes.json` | Keep the 2 GPU-hour accounting honest | constraint |
| `log_training` now **adds** to an existing entry (base overwrote it); `train_hours()` clamps each `time=` cap to the remaining budget minus a 0.1 h margin, with an assert before training | A retrain could hide earlier spend; the budget is now checked before training, not only after | constraint |
| New **project config cell** (YAML, saved to `configs/project.yaml`): counting line default and overrides (line or polygon), UA-DETRAC calibration (placeholder), speed parameters, chart bins, VS13 split, VS13 car lengths, A5 laptop figures, viva inputs. Per-sequence YAMLs are regenerated from it on every run. | Spec: counting line and calibration come from config, not code. Base hard-coded the 0.06 m/px placeholder and could keep stale per-sequence YAMLs after a restore. | F4, F5, A3, viva |
| VS13 car lengths moved into the config with `TODO(Mim): verify` comments; same approximate values as base, no new values (`MercedesAMG550: null`) | Lengths are approximate and must be checked against manufacturer specs | A4 |
| Ground-truth counts use the same ignore mask as predicted counts | Symmetric comparison for counting accuracy | A3 |
| `CFG["mask_ignore_in_train"] = False` (optional): greys out ignore regions in UA-DETRAC training/val images, written to the temp folder | Unlabelled vehicles in ignore regions teach the detector to suppress real cars. Off by default, so the working setup is unchanged. | A2 (only if enabled) |
| `build_track_table` uses `to_dict("records")` instead of `itertuples` | `itertuples` renames the `class` column | F6 |
| VS13: vehicle name falls back to the parent folder; raw speeds are cached with the length used and rescaled when a length is corrected in the config; per-video test results CSV | Robust to file naming; correcting a length needs no re-detection | A4 |
| VS13 speed/calibration helpers (`vs13_speed_raw`, `fit_calib`, …) moved into the core library | Testable without data | A4 |
| Part H: GPU benchmark prints the GPU name and warns if it is not a T4; new **Kaggle CPU** benchmark labelled as such (not the laptop) | Correct wording for both devices | A5 |
| New `scripts/laptop_fps.py` (laptop CPU FPS, loads the notebook's core cells; nothing Kaggle-specific); results go under `a5:` in the config | A5 needs the laptop CPU figure | A5 |
| `viva()`: inputs from the config cell (or arguments), split auto-detected, asserts the cached weights and configs exist, adds MOT metrics and counting accuracy, correct VS13 example path, elapsed-time check; fast-path instructions for a fresh session | Spec: counts, MOT metrics and speed in < 15 min | viva |
| Summary: PASS/FAIL/NOT RUN per row, laptop and Kaggle CPU FPS rows, GPU-hour ledger row | One table for A1–A5 + constraint | all |
| Cells split into definitions and execution (B.1/B.4, C.1/C.2, F.1–F.3, G.1/G.2); core cells tagged `core` | Viva fast path and local smoke tests | – |
| Local runs: `WORK`/`INPUT` resolved to absolute paths; `count_table` uses `sum(axis=1)` | Found by smoke tests (relative path after `chdir`; pandas 4 deprecation) | – |

Checks: `nbformat` validation and `ast.parse` of every code cell; `pytest tests`: 17 passed (NumPy 2.5, pandas 3.1, motmetrics 1.4); pyflakes reports no undefined names. Not yet run on Kaggle.
