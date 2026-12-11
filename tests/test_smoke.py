"""Smoke tests with synthetic frames and a fake detector: tracker, counter, MOT evaluation, speed, MOG2,
outputs, RESTORE_FROM / GPU ledger and the laptop FPS script. No Kaggle data, no ultralytics."""
import json
import os
import random
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from conftest import REPO, set_restore_from

W, H, FPS = 960, 540, 25


# ----------------------------------------------------------------------------- synthetic UA-DETRAC-like scene
def synthetic_scene(n_frames=100):
    """GT in UA-DETRAC form {frame: [(id, l, t, w, h, type)]}: two cars and a bus go down, one van goes up,
    one parked car never crosses the line at y = 0.6 * H = 324."""
    gt = {f: [] for f in range(1, n_frames + 1)}
    specs = [  # id, x, y0, vy (px/frame), w, h, type, first, last
        (1, 100, 40, 4.0, 80, 50, "car", 1, 100),
        (2, 400, 20, 5.0, 90, 60, "car", 10, 90),
        (3, 700, 480, -4.5, 70, 45, "van", 5, 95),
        (4, 250, 60, 0.0, 80, 50, "car", 1, 100),
        (5, 550, 10, 4.0, 120, 80, "bus", 20, 100),
    ]
    for tid, x, y0, vy, w, h, vt, a, b in specs:
        for f in range(a, b + 1):
            y = y0 + vy * (f - a)
            if -h < y < H:
                gt[f].append((tid, float(x), float(y), float(w), float(h), vt))
    return gt


def fake_detector(gt, rng, miss=0.05, noise=1.5):
    """GT boxes + Gaussian noise; some misses become low-confidence detections; sparse low-conf false positives."""
    dets = []
    for f in sorted(gt):
        rows = []
        for tid, l, t, w, h, vt in gt[f]:
            cls = ["car", "van", "bus", "others"].index(vt)
            box = np.array([l, t, l + w, t + h]) + rng.normal(0, noise, 4)
            u = rng.random()
            if u < miss:
                continue
            conf = 0.3 if u < 2 * miss else rng.uniform(0.6, 0.95)
            rows.append([*box, conf, cls])
        if f % 10 == 0:
            x, y = rng.uniform(0, W - 60), rng.uniform(0, H - 40)
            rows.append([x, y, x + 60, y + 40, 0.15, 0])
        dets.append(np.array(rows, float).reshape(-1, 6))
    return dets


def test_tracker_counter_and_mot(lib):
    rng = np.random.default_rng(0)
    gt = synthetic_scene()
    dets = fake_detector(gt, rng)
    params = dict(high=0.5, low=0.1, new=0.6, match_iou=0.3, second_iou=0.5, buffer=30, min_len=5)
    tracks = lib["run_tracker"](dets, params, lib["DETRAC_CLASSES"])

    summ = lib["mot_summary"]([lib["mot_accumulate"](gt, tracks)], ["synthetic"])
    ov = summ.loc["OVERALL"]
    assert ov["mota"] > 0.85, summ
    assert ov["idf1"] > 0.85, summ
    assert ov["num_switches"] <= 1

    line_cfg = dict(mode="line", line=[[0, 0.6 * H], [W, 0.6 * H]], direction_names=dict(pos="down", neg="up"))
    ev_pred = lib["count_tracks"](tracks, line_cfg, FPS)
    ev_gt = lib["count_tracks"](lib["gt_to_tracks"](gt), line_cfg, FPS)
    assert len(ev_gt) == 4                                          # cars 1, 2, bus 5 down; van 3 up; parked car 4 never
    assert sorted(ev_gt.direction) == ["down", "down", "down", "up"]
    assert lib["counting_accuracy"](len(ev_pred), len(ev_gt)) == 1.0
    tbl_p, tbl_g = lib["count_table"](ev_pred, lib["DETRAC_CLASSES"]), lib["count_table"](ev_gt, lib["DETRAC_CLASSES"])
    assert tbl_p.loc["van", "up"] == 1 and tbl_g.loc["bus", "down"] == 1
    assert (tbl_p["total"] == tbl_g["total"]).all()               # majority-vote classes agree with GT

    # per-track table + chart + video (F6) without a dataset
    mapper = lib["GroundMapper"](dict(mode="scale", meters_per_pixel=0.06))
    tab = lib["build_track_table"](tracks, ev_pred, mapper, FPS, dict(win=7, lag=3, trim=0.1, min_obs=8))
    assert set(tab.columns) >= {"track_id", "class", "direction", "crossing_time_s", "mean_speed_kmh"}
    assert (tab.direction != "").sum() == 4
    car1 = tab.loc[tab.direction == "down"].mean_speed_kmh.min()
    assert 15 < car1 < 30                                          # 4 px/frame * 25 fps * 0.06 m/px = 21.6 km/h


def test_counting_accuracy_is_clipped_and_skips_zero_truth(lib):
    acc, summ = lib["counting_accuracy"], lib["counting_summary"]
    assert acc(25, 10) == 0.0 and acc(8, 10) == 0.8 and acc(12, 10) == 0.8 and np.isnan(acc(3, 0))
    s = summ([25, 8, 3], [10, 10, 0])                       # v2 would have averaged -0.5 and 0.8
    assert s["acc_mean"] == pytest.approx(0.4) and s["n_seqs"] == 2 and s["n_zero_true"] == 1
    assert s["total_pred"] == 36 and s["total_true"] == 20 and s["acc_total"] == pytest.approx(0.2)


def test_overlay_panel_is_readable_on_bright_frames(lib, tmp_path):
    img = np.full((120, 200, 3), 255, np.uint8)
    lib["draw_count_panel"](img, ["car  down:3  up:1"])
    assert img[2:20, 2:60].mean() < 200                       # darkened panel behind the counts
    lib["put_label"](img, "car #7", (100, 100))
    assert img[88:102, 98:150].mean() < 200
    tracks = {1: dict(frames=[1, 2], boxes=[[10, 10, 40, 30], [12, 12, 42, 32]], cls_name="car")}
    ev = pd.DataFrame(dict(frame=[2], direction=["down"], **{"class": ["car"]}))
    paths = []
    for k in (1, 2):
        p = tmp_path / f"{k}.jpg"; cv2.imwrite(str(p), np.full((60, 80, 3), 230, np.uint8)); paths.append(p)
    f = lib["save_annotated_frame"](paths, tracks, ev, dict(mode="line", line=[[0, 30], [80, 30]]), tmp_path / "f.png", ["car"])
    assert f == 2 and (tmp_path / "f.png").exists()


def test_ignore_regions(lib):
    mask, integ = lib["make_ignore"]([[600, 0, 360, 200]], W, H)
    fi = lib["frac_inside"](np.array([[700, 50, 800, 150], [550, 50, 650, 150], [10, 300, 60, 340]]), integ)
    assert np.allclose(fi, [1.0, 0.5, 0.0], atol=0.02)
    # a detection >= 50 % inside the ignore region never becomes a track
    dets = [np.array([[700, 50, 800, 150, 0.9, 0], [100, 300, 180, 350, 0.9, 0]], float) for _ in range(10)]
    tr = lib["run_tracker"](dets, dict(high=0.5, low=0.1, new=0.6, match_iou=0.3, second_iou=0.5, buffer=30, min_len=5),
                            lib["DETRAC_CLASSES"], integ, 0.5)
    assert len(tr) == 1


def test_counter_edge_cases(lib):
    VC = lib["VirtualCounter"]
    vc = VC(dict(mode="line", line=[[0, 100], [200, 100]], direction_names=dict(pos="down", neg="up")))
    evs = [vc.update(1, (50, y), f) for f, y in enumerate([90, 110, 90, 110, 90], 1)]
    assert sum(e is not None for e in evs) == 1 and evs[1]["direction"] == "down"     # counted once
    evs = [vc.update(2, (300, y), f) for f, y in enumerate([90, 110], 1)]             # crosses the extension only
    assert all(e is None for e in evs)
    evs = [vc.update(3, (50, y), f) for f, y in enumerate([120, 80], 1)]
    assert evs[1]["direction"] == "up"
    pc = VC(dict(mode="polygon", polygon=[[0, 0], [100, 0], [100, 100], [0, 100]]))
    evs = [pc.update(1, p, f) for f, p in enumerate([(150, 50), (50, 50), (150, 50), (50, 50)], 1)]
    assert sum(e is not None for e in evs) == 1 and evs[1]["direction"] == "in"
    assert lib["majority_class"]([0, 1, 1, 0], [0.9, 0.2, 0.2, 0.9]) == 0             # tie -> higher confidence


def test_parse_detrac_xml(lib, tmp_path):
    xml = """<sequence name="MVI_00001">
      <ignored_region><box left="10" top="20" width="30" height="40"/></ignored_region>
      <frame density="1" num="1"><target_list>
        <target id="7"><box left="100" top="50" width="80" height="40"/><attribute vehicle_type="van"/></target>
      </target_list></frame>
      <frame density="0" num="2"/>
    </sequence>"""
    p = tmp_path / "MVI_00001.xml"
    p.write_text(xml)
    g = lib["parse_detrac_xml"](p)
    assert g["name"] == "MVI_00001" and g["ignored"] == [[10, 20, 30, 40]]
    assert g["frames"][1] == [(7, 100.0, 50.0, 80.0, 40.0, "van")] and g["frames"][2] == []
    tr = lib["gt_to_tracks"](g["frames"])
    assert tr[7]["cls_name"] == "van"


def test_speed_ground_plane(lib):
    rng = np.random.default_rng(1)
    mapper = lib["GroundMapper"](dict(mode="scale", meters_per_pixel=0.05))
    f = np.arange(1, 61)
    pts = np.stack([100 + 10 * (f - 1), np.full(len(f), 300.0)], 1) + rng.normal(0, 1.0, (len(f), 2))
    v = lib["track_speed_kmh"](f, pts, FPS, mapper)
    assert abs(v - 45.0) < 2.0, v                                  # 10 px * 0.05 m * 25 fps = 12.5 m/s
    hm = lib["GroundMapper"](dict(mode="homography", image_points=[[0, 0], [100, 0], [0, 100], [100, 100]],
                                  world_points_m=[[0, 0], [10, 0], [0, 10], [10, 10]]))
    assert np.allclose(hm.to_world([[50, 50]]), [[5, 5]], atol=1e-4)
    assert np.isnan(lib["track_speed_kmh"](f[:3], pts[:3], FPS, mapper))


def test_vs13_speed_and_calibration(lib):
    rng = np.random.default_rng(2)
    Wimg, fps, L, w, kmh = 1280, 30.0, 4.4, 220.0, 60.0
    vpx = kmh / 3.6 * w / L / fps                                  # px per frame
    n = int((Wimg + 2 * w) / vpx) + 10
    boxes = np.full((n + 20, 5), np.nan)
    for k in range(n):
        x1 = -w + vpx * k + rng.normal(0, 1.0)
        x2 = x1 + w + rng.normal(0, 1.0)
        if x2 <= 0 or x1 >= Wimg:
            continue
        boxes[10 + k] = [max(0.0, x1), 300, min(float(Wimg), x2), 420, 0.9]    # clipped at the image edge
    raw, used = lib["vs13_speed_raw"](boxes, fps, L, Wimg)
    assert abs(raw - kmh) < 2.0, raw
    assert used < np.sum(~np.isnan(boxes[:, 0]))                  # edge frames were ignored

    picked = lib["vs13_pick_boxes"]([np.array([[0, 0, 10, 10, 0.9, 2], [0, 0, 100, 50, 0.8, 2]]), np.zeros((0, 6))])
    assert picked[0, 2] == 100 and np.isnan(picked[1, 0])

    true = np.array([40, 55, 70, 85, 100], float)
    df = pd.DataFrame(dict(speed=true, raw_kmh=(true - 5) / 1.1))
    a, b = lib["fit_calib"](df, "affine")
    assert abs(a - 1.1) < 1e-6 and abs(b - 5) < 1e-6
    assert np.allclose(lib["apply_calib"](df, (a, b)), true)
    a0, b0 = lib["fit_calib"](df, "scale")
    assert b0 == 0.0 and a0 > 1


def moving_blob_frames(folder, n=80, size=(240, 320), start=(20, 100), step=(0, 3), box=(30, 20), color=220):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3)
    paths, truth = [], []
    for k in range(n):
        img = np.clip(100 + rng.normal(0, 3, (*size, 3)), 0, 255).astype(np.uint8)
        x = int(start[0] + step[0] * k); y = int(start[1] + step[1] * k)
        cv2.rectangle(img, (x, y), (x + box[0], y + box[1]), (color, color, color), -1)
        p = folder / f"{k + 1:05d}.jpg"
        cv2.imwrite(str(p), img)
        paths.append(p); truth.append([x, y, x + box[0], y + box[1]])
    return paths, np.array(truth, float)


def test_mog2_baseline_and_outputs(lib, tmp_path):
    paths, truth = moving_blob_frames(tmp_path / "seq", step=(3, 0), start=(10, 100))   # moves right
    dets = lib["mog2_blob_dets"](paths, warmup=10)
    # frames 15-29: the blob still merges with the ghost of its start position (a known MOG2 failure mode)
    hits = [len(d) > 0 and lib["iou_xyxy"](truth[k], d[:, :4]).max() > 0.5 for k, d in enumerate(dets) if k >= 30]
    assert len(hits) == 50 and np.mean(hits) > 0.95
    tracks = lib["run_tracker"](dets, lib["BASE_PARAMS"], ["blob"])
    assert len(tracks) == 1
    vline = dict(mode="line", line=[[160, 0], [160, 240]], direction_names=dict(pos="left", neg="right"))
    ev = lib["count_tracks"](tracks, vline, FPS)
    assert len(ev) == 1 and ev.iloc[0]["direction"] == "right"

    out_mp4, out_png = tmp_path / "demo.mp4", tmp_path / "per_minute.png"
    lib["render_video"](paths, tracks, ev, vline, out_mp4, FPS, ["blob"])
    lib["plot_per_minute"](ev, out_png, 60, ["blob"])
    lib["plot_per_minute"](ev.iloc[0:0], tmp_path / "empty.png", 60, ["blob"])
    assert out_mp4.stat().st_size > 1000 and out_png.stat().st_size > 1000


def test_project_config_and_camera_yaml(lib, tmp_path):
    P = lib["PCFG"]
    v = P["vs13"]
    assert v["train_vehicles"] == ["CitroenC4Picasso", "OpelInsignia", "Mazda3", "Peugeot3008"]
    assert v["test_vehicles"] == ["Peugeot208"]
    for car in v["train_vehicles"] + v["test_vehicles"]:
        assert v["car_length_m"][car]
    assert v["car_length_m"]["MercedesAMG550"] is None               # unknown, not invented
    assert "TODO" in lib["PROJECT_CFG_YAML"] and "APPROXIMATE" in lib["PROJECT_CFG_YAML"]

    cfg = lib["write_camera_cfg"](tmp_path / "a.yaml", "MVI_1", 960, 540, 25)
    assert cfg["counting"]["line"] == [[0.0, 324.0], [960.0, 324.0]]
    assert cfg["calibration"] == P["uadetrac_calibration"]["default"]
    P["counting"]["line_overrides"]["MVI_2"] = [[0, 100], [960, 200]]
    P["counting"]["polygon_overrides"]["MVI_3"] = [[0, 0], [10, 0], [10, 10]]
    try:
        assert lib["write_camera_cfg"](tmp_path / "b.yaml", "MVI_2", 960, 540, 25)["counting"]["line"][1] == [960.0, 200.0]
        assert lib["load_camera_cfg"](tmp_path / "b.yaml")["counting"]["line"][1] == [960.0, 200.0]
        assert lib["write_camera_cfg"](tmp_path / "c.yaml", "MVI_3", 960, 540, 25)["counting"]["mode"] == "polygon"
    finally:
        P["counting"]["line_overrides"].clear(); P["counting"]["polygon_overrides"].clear()


# ----------------------------------------------------------------------------- Part 0: RESTORE_FROM + ledger
def _run_part0(nb, restore_from, cwd):
    src = next("".join(c["source"]) for c in nb["cells"]
               if c["cell_type"] == "code" and "".join(c["source"]).startswith("# [0.2]"))
    src = set_restore_from(src, restore_from)
    ns = dict(os=os, json=json, shutil=shutil, tempfile=tempfile, random=random, np=np, Path=Path, HAS_CUDA=False)
    old = os.getcwd()
    os.chdir(cwd)
    try:
        exec(compile(src, "<part0>", "exec"), ns)
    finally:
        os.chdir(old)
    return ns


def _fake_output(root, ledger=None):
    (root / "outputs").mkdir(parents=True)
    (root / "configs").mkdir()
    (root / "outputs" / "dhaka_best.pt").write_bytes(b"weights")
    (root / "configs" / "tracker.yaml").write_text("high: 0.5\n")
    if ledger is not None:
        (root / "outputs" / "train_ledger.json").write_text(json.dumps(ledger))


def test_restore_uses_real_ledger_entry(nb, tmp_path, capsys):
    _fake_output(tmp_path / "prev" / "nested", ledger={"dhaka_ai": 0.93})
    ns = _run_part0(nb, tmp_path / "prev", tmp_path)
    assert ns["RESTORED_DHAKA"] and ns["DHAKA_BEST"].exists()
    assert ns["read_ledger"]() == {"dhaka_ai": 0.93}
    assert (ns["WORK"] / "configs" / "tracker.yaml").exists()
    assert "WARNING" not in capsys.readouterr().out
    assert abs(ns["train_hours"](0.7) - 0.7) < 1e-9                  # 2.0 - 0.93 - 0.1 > 0.7
    ns["log_training"]("ua_detrac", 0.5 * 3600)
    ns["log_training"]("ua_detrac", 0.25 * 3600)                      # a re-run accumulates
    assert ns["read_ledger"]()["ua_detrac"] == 0.75
    with pytest.raises(AssertionError, match="budget exceeded"):
        ns["log_training"]("ua_detrac", 0.5 * 3600)


def test_restore_without_ledger_falls_back_with_warning(nb, tmp_path, capsys):
    _fake_output(tmp_path / "prev")
    ns = _run_part0(nb, tmp_path / "prev", tmp_path)
    assert ns["read_ledger"]() == {"dhaka_ai": 1.0}
    assert "WARNING" in capsys.readouterr().out
    assert ns["LEDGER_NOTES"].exists()


def test_restore_errors_are_clear(nb, tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(AssertionError, match="contains no dhaka_best.pt"):
        _run_part0(nb, tmp_path / "empty", tmp_path)
    with pytest.raises(AssertionError, match="does not exist"):
        _run_part0(nb, tmp_path / "missing", tmp_path)


def test_no_restore_trains_from_scratch(nb, tmp_path):
    ns = _run_part0(nb, None, tmp_path)
    assert not ns["RESTORED_DHAKA"] and not ns["DHAKA_BEST"].exists()
    assert ns["read_ledger"]() == {} and abs(ns["train_hours"](1.0) - 1.0) < 1e-9


# ----------------------------------------------------------------------------- laptop FPS script
def test_laptop_fps_script(tmp_path):
    sys.path.insert(0, str(REPO / "scripts"))
    try:
        import laptop_fps
    finally:
        sys.path.pop(0)
    moving_blob_frames(tmp_path / "frames", n=70, start=(140, 10), step=(0, 3))      # moves down through y = 144
    res = laptop_fps.main(["--source", str(tmp_path / "frames"), "--frames", "50", "--warmup", "5", "--fake-detector"])
    assert res["frames_timed"] == 50 and res["fps_end_to_end"] > 0 and res["crossings"] == 1
    assert res["cpu_model"] and res["logical_cpus"]
    src = (REPO / "scripts" / "laptop_fps.py").read_text(encoding="utf-8")
    assert "/kaggle" not in src and "import kaggle" not in src
