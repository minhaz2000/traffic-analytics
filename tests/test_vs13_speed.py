"""v3 VS13 speed estimator: real frame rate, passing-car selection, the three estimators and LOVO calibration.

* Synthetic videos at known fps (25, 30, 50 and 12) and known speed, run through the notebook's own vs13_estimate_video()
  with the fake bright-blob detector (video decoding, fps reading, detection cache, estimators).
* A perspective simulation of VS13-like cameras (pure NumPy boxes with jitter): a camera looking down the road reproduces
  v2's failure signature (raw ~ intercept + small slope) while the v3 choice on the training cars recovers the speed.
"""
import cv2
import numpy as np
import pandas as pd
import pytest

from test_pipeline import _noise_bg, env  # noqa: F401,F811  (env is a fixture)


def write_car_video(path, speed_kmh, length_m, fps, w=80, h=30, W=320, H=180, parked=False):
    """one car (bright rectangle, w px = length_m) passing side-on at speed_kmh; optional bigger parked car"""
    rng = np.random.default_rng(int(speed_kmh * fps))
    vpx = speed_kmh / 3.6 * w / length_m / fps                      # px per frame
    n = int((W + 2 * w) / vpx) + 8
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    assert wr.isOpened()
    for k in range(n):
        img = _noise_bg(rng, H, W, 70)
        x1 = int(round(-w + vpx * (k - 2)))
        if x1 + w > 0 and x1 < W:
            cv2.rectangle(img, (max(0, x1), 40), (min(W - 1, x1 + w - 1), 40 + h - 1), (240, 240, 240), -1)
        if parked:                                                  # larger than the moving car: v2 picks it
            cv2.rectangle(img, (60, 120), (259, 175), (240, 240, 240), -1)
        wr.write(img)
    wr.release()
    return n


@pytest.mark.parametrize("fps", [25.0, 30.0, 50.0, 12.0])
def test_speed_from_video_at_known_fps(env, tmp_path, fps):
    ns = env
    L = 4.4
    for spd in (35.0, 70.0, 100.0):
        p = tmp_path / f"Car_{fps:g}_{spd:g}.mp4"
        n = write_car_video(p, spd, L, fps)
        ns["VS13_LENGTH_M"]["Car"] = L
        r = ns["vs13_estimate_video"](p, "Car")
        assert abs(r["fps"] - fps) < 0.01 and r["fps_source"] == "container", r      # the real fps, not 25 / 30
        assert r["n_video_frames"] == n and r["W"] == 320 and r["H"] == 180
        assert abs(r["raw_cross"] - spd) / spd < 0.03, (fps, spd, r)                 # km/h before any calibration
        if fps >= 25:
            assert abs(r["raw_frames"] - spd) / spd < 0.05, (fps, spd, r)
        r2 = ns["vs13_estimate_video"](p, "Car")                                     # second call reads the cache
        assert r2["raw_cross"] == r["raw_cross"]
    assert len(list((ns["DIRS"]["cache"] / "vs13").glob("*.npz"))) == 3


def test_parked_car_does_not_hijack_the_estimate(env, tmp_path):
    """v2 measured the largest box in every frame: a bigger parked car gives ~0 km/h. v3 follows the moving car."""
    ns = env
    p = tmp_path / "Car_60.mp4"
    write_car_video(p, 60.0, 4.4, 25.0, parked=True)
    ns["VS13_LENGTH_M"]["Car"] = 4.4
    r = ns["vs13_estimate_video"](p, "Car")
    assert r["raw_v2"] < 10                                                          # v2: the parked car
    assert abs(r["raw_cross"] - 60) / 60 < 0.03 and r["travel_px"] > 200


def test_choose_fps(lib):
    choose = lib["choose_fps"]
    ts30 = np.arange(50) * 1000 / 30
    assert choose(30.0, ts30)[0] == 30.0 and choose(30.0, ts30)[2] == "container"
    fps, fps_ts, src = choose(25.0, np.arange(50) * 1000 / 50)                      # container metadata wrong
    assert abs(fps - 50) < 1e-6 and src == "timestamps"
    assert abs(choose(0.0, ts30)[0] - 30) < 1e-6                                     # no metadata
    assert choose(0.0, np.zeros(10))[2].startswith("DEFAULT")


def test_counting_and_mad_helpers(lib):
    keep = lib["mad_keep"]([10, 10.5, 9.5, 10.2, 55.0])
    assert 55.0 not in keep and len(keep) == 4


# ----------------------------------------------------------------------------- perspective simulation (no video)
def sim_dets(v_kmh, L, rng, fps=25.0, yaw_deg=0.0, D=6.0, Wc=1.8, W=1280, H=720, hfov=70, jitter=1.0,
             x_start=60.0, x_end=-30.0, cam_h=1.2, car_h=1.5):
    """boxes of a car driving along a straight road (lateral offset D) seen by a pinhole camera turned by yaw_deg
    towards the approaching traffic; Gaussian box jitter; boxes clipped to the image like a detector's"""
    f = W / 2 / np.tan(np.radians(hfov / 2))
    th, v = np.radians(yaw_deg), v_kmh / 3.6
    dets = []
    for k in range(int((x_start - x_end) / v * fps)):
        xr = x_start - v * k / fps
        P = np.array(np.meshgrid([xr, xr + L], [D, D + Wc], [cam_h, cam_h - car_h])).reshape(3, -1).T
        xc = P[:, 0] * np.cos(th) - P[:, 1] * np.sin(th)
        zc = P[:, 0] * np.sin(th) + P[:, 1] * np.cos(th)
        rows = []
        if (zc > 0.5).all():
            u, vv = f * xc / zc + W / 2, f * P[:, 2] / zc + H / 2
            x1, x2 = np.clip([u.min(), u.max()], 0, W)
            y1, y2 = np.clip([vv.min(), vv.max()], 0, H)
            if x2 - x1 > 8 and y2 - y1 > 8:
                b = np.array([x1, y1, x2, y2]) + rng.normal(0, jitter, 4)
                b[[0, 2]] = np.clip(b[[0, 2]], 0, W)
                b[[1, 3]] = np.clip(b[[1, 3]], 0, H)
                rows.append([*b, 0.9, 2])
        dets.append(np.array(rows, float).reshape(-1, 6))
    return dets


CARS = {"A": 4.47, "B": 4.83, "C": 4.46, "D": 4.37, "T": 3.96}          # T = held-out test car
CFG = dict(edge_margin=0.01, smooth_win=5, min_frames=5, n_cols=11, min_cols=3, side_frac=0.8, mad_k=3.0)


def simulate(lib, fps=25.0, **scene):
    rng, rows = np.random.default_rng(1), []
    for car, L in CARS.items():
        for spd in np.arange(30, 106, 7.0):
            r = lib["vs13_estimate_from_dets"](sim_dets(spd, L, rng, fps=fps, **scene), fps, 1280, 720, L, CFG)
            rows.append(dict(vehicle=car, speed=spd, **r))
    df = pd.DataFrame(rows)
    tr, te = df[df.vehicle != "T"].reset_index(drop=True), df[df.vehicle == "T"].reset_index(drop=True)
    method, mode, tab = lib["vs13_choose"](tr, list("ABCD"))
    est, _ = lib["vs13_predict"](te, lib["vs13_fit"](tr, method, mode))
    return df, method, float(np.nanmean(np.abs(est - te.speed))), tab


def test_side_on_camera_cross_estimator(lib):
    df, method, mae, _ = simulate(lib, yaw_deg=0, D=6)
    ratio = df.raw_cross / df.speed
    assert method == "cross" and mae < 2.0
    assert 0.85 < ratio.median() < 1.15 and ratio.std() / ratio.mean() < 0.03        # km/h before calibration


def test_side_on_camera_at_30_fps(lib):
    df, method, mae, _ = simulate(lib, fps=30.0, yaw_deg=0, D=6)
    assert method == "cross" and mae < 2.0 and 0.85 < (df.raw_cross / df.speed).median() < 1.15


def test_down_the_road_camera_reproduces_v2_failure_and_v3_recovers(lib):
    """camera looking along the road: the car is seen approaching for ~200 frames and never side-on. v2's raw speed is
    ~2 km/h + 0.1 x true (the signature of the real v2 CSV: intercept + small slope); the training-car choice picks the
    looming estimator, which is proportional to the speed."""
    df, method, mae, tab = simulate(lib, yaw_deg=70, D=3, x_start=150, jitter=1.5)
    slope, icept = np.polyfit(df.speed, df.raw_v2, 1)
    assert slope < 0.2 and icept > 1.0                                                # compressed, offset: v2 fails
    assert df.n_v2.median() > 150                                                     # many frames regardless of speed
    assert method == "loom" and mae < 4.0, tab
    ls, li = np.polyfit(df.speed, df.raw_loom, 1)
    assert abs(li) < 0.1 * ls * df.speed.mean()                                       # ~proportional (no offset)


def test_calibration_lovo_uses_training_cars_only(lib):
    df, method, _, _ = simulate(lib, yaw_deg=30, D=8)
    tr = df[df.vehicle != "T"].reset_index(drop=True)
    est, used = lib["vs13_lovo"](tr, list("ABCD"), method, "affine")
    assert np.isfinite(est).mean() > 0.9 and set(used) <= {"cross", "frames", "loom"}
    cal = lib["vs13_fit"](tr, method, "scale")
    assert all(b == 0.0 for a, b in cal["coef"].values())
    assert lib["fit_line"]([0, 0, 0], [30, 50, 70], "affine")[0] != lib["fit_line"]([0, 0, 0], [30, 50, 70], "affine")[0]  # NaN
