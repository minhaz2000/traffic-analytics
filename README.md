# Project 2: Mixed-Traffic Analytics

Vehicle detection, tracking, counting and speed estimation for mixed traffic, in one Kaggle notebook.

**Author:** Md. Minhazur Rahman Mim (solo university project)

The pipeline lives in `notebooks/traffic_analytics_vN.ipynb` (newest = highest N; older versions are kept unchanged, see `notebooks/CHANGELOG.md`). `notebooks/reference/kaggle_base.ipynb` is the original base notebook.

## What each part of the notebook does

| Part | What it does | Spec / acceptance |
|---|---|---|
| 0 | Setup, `CFG`, dataset path discovery (deep Kaggle paths + recursive fallback), `RESTORE_FROM`, GPU-hour ledger, **project config cell (YAML)** with counting lines, calibration, speed settings, VS13 car lengths, viva inputs | ≤ 2 GPU-hours of training |
| Core library | ByteTrack-lite tracker (Kalman filter + two-stage IoU association), majority-vote class per track, `VirtualCounter` (each track counted once, direction from the cross-product sign), `GroundMapper` (homography / scale), speed smoothing + central differences + trimmed mean, VS13 speed `v = L·|dx/dt|/w`, MOT metrics with an own IoU matrix | F3, F4, F5 |
| A | Dhaka-AI: VOC → YOLO, rarity-aware 80/10/10 split, YOLOv8s training with a time cap, per-class AP for all 21 classes | F2, **A1** |
| B | UA-DETRAC: XML parsing with ignore regions (detections ≥ 50 % inside are dropped), detector fine-tuning, detection cache | F2 |
| C | MOG2 background-subtraction baseline with the same tracker and counter | F1 |
| D | Offline tracker tuning on cached detections of UA-DETRAC **train** sequences | F3 |
| E | MOTA / IDF1 on ≥ 10 UA-DETRAC test sequences; counting accuracy vs. ground-truth counts from the same counter | **A2, A3** |
| F | VS13 speed: known car length, edge frames ignored, linear calibration fitted on training cars only (leave-one-vehicle-out check), test on Peugeot208 | F5, **A4** |
| G | Annotated video, per-track / per-crossing / count CSVs, per-minute and summary plots in `/kaggle/working/outputs` | F6 |
| H | FPS on the T4 GPU and on the Kaggle CPU (laptop CPU via `scripts/laptop_fps.py`) | **A5** |
| I | `viva()`: unseen UA-DETRAC sequence + new counting line from the config + one VS13 video → counts, MOT metrics, speed in < 15 min | – |
| Summary | A1–A5 table with PASS / FAIL, GPU-hour ledger | – |

## Datasets (Kaggle inputs)

| Dataset | Kaggle | Path used in the notebook |
|---|---|---|
| Dhaka-AI (21 classes, Pascal-VOC XML) | [rifat963/dhakaai-dhaka-based-traffic-detection-dataset](https://www.kaggle.com/datasets/rifat963/dhakaai-dhaka-based-traffic-detection-dataset) | `/kaggle/input/datasets/rifat963/dhakaai-dhaka-based-traffic-detection-dataset` |
| UA-DETRAC (images + train/test XML) | `mmrminhaz/ua-detrac` (own upload) | `/kaggle/input/datasets/mmrminhaz/ua-detrac` |
| VS13 (car folders + description PDF) | `mmrminhaz/vs13-dataset` (own upload) | `/kaggle/input/datasets/mmrminhaz/vs13-dataset` |

If a path does not exist, the notebook searches `/kaggle/input` recursively.

## How to run on Kaggle

**Submitted version:** `notebooks/traffic_analytics_final.ipynb` (live viva: the VIVA cell at its top). **v3 and later:** follow the *How to run* box at the top of the notebook. By default it runs in **fast mode** from the `mmrminhaz/traffic-restore-pack` dataset (no training; ≈ 1–1.5 h) with four inputs (restore pack, UA-DETRAC, VS13, Dhaka-AI). Set `RESTORE_FROM = None` for a full run from scratch. The steps below describe the full run.

1. Create or open the notebook on Kaggle and upload the newest `notebooks/traffic_analytics_vN.ipynb`.
2. **Add Input:** attach the three datasets above.
3. **Settings:** Accelerator **GPU T4**, Internet **on** (for `pip install ultralytics motmetrics` and the COCO `yolov8s.pt`).
4. Optional: in Part 0 set `RESTORE_FROM` to a previous notebook output that contains `dhaka_best.pt` (add that output as an input first). Part A training is then skipped, and the previous weights, configs, caches and GPU-hour ledger are reused. Leave it `None` to train from scratch within the 2 GPU-hour budget.
5. Edit the **project config cell** if needed (counting lines, calibration, VS13 split, viva inputs). **Verify the VS13 car lengths** (marked TODO) against the manufacturer specifications.
6. **Run All**. Results are in `/kaggle/working/outputs`; *Save Version* to keep them.

## Laptop CPU FPS (A5)

`scripts/laptop_fps.py` runs detector + tracker + line counter frame by frame on the laptop CPU and prints the FPS together with the CPU model and thread count. It loads the tracker and counter from the notebook's core-library cells, so it benchmarks the same code. Nothing in it depends on Kaggle.

```powershell
pip install ultralytics opencv-python numpy scipy pandas matplotlib pyyaml
python scripts/laptop_fps.py --weights C:\path\to\dhaka_best.pt --source C:\path\to\video.mp4 --frames 300
# an image folder works too, e.g. one UA-DETRAC sequence:
python scripts/laptop_fps.py --weights C:\path\to\dhaka_best.pt --source C:\path\to\MVI_39031 --imgsz 800
```

Options: `--imgsz` (default 640), `--threads N` (torch threads), `--line x1,y1,x2,y2`, `--tracker-yaml configs/tracker.yaml` (tuned values from Kaggle), `--out result.json`. Download `dhaka_best.pt` from the Kaggle notebook output (`outputs/dhaka_best.pt`). Put the printed FPS, CPU model and threads under `a5:` in the notebook's config cell so the summary table shows them.

## Local checks (no datasets needed)

```powershell
pip install --user numpy pandas opencv-python-headless scipy pyyaml motmetrics nbformat pytest matplotlib
python -m pytest tests -q
```

`tests/test_notebook.py` validates the newest notebook with `nbformat` and parses every code cell. `tests/test_smoke.py` runs the notebook's library cells on synthetic frames with a fake detector: tracker, counter, MOT evaluation, speed and calibration, MOG2, outputs, `RESTORE_FROM` with the ledger, and the laptop script.

## Results

Placeholder: filled in from `outputs/results_summary.csv` after a full Kaggle run.

| ID | Metric | Target | Result | PASS / FAIL |
|---|---|---|---|---|
| A1 | Dhaka-AI test mAP@0.5 (classes with ≥ 50 train instances) | ≥ 0.45 | _tbd_ (Part A alone, earlier run: 0.596) | _tbd_ |
| A2 | UA-DETRAC test MOTA | ≥ 0.50 | _tbd_ | _tbd_ |
| A2 | UA-DETRAC test IDF1 | ≥ 0.55 | _tbd_ | _tbd_ |
| A3 | Counting accuracy | ≥ 90 % | _tbd_ | _tbd_ |
| A4 | VS13 speed MAE (Peugeot208) | ≤ 8 km/h | _tbd_ | _tbd_ |
| A5 | End-to-end FPS on T4 | ≥ 15 | _tbd_ | _tbd_ |
| A5 | End-to-end FPS on laptop CPU | report | _tbd_ | – |
| – | Detector training GPU-hours | ≤ 2.0 | _tbd_ | _tbd_ |
