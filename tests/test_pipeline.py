"""PREFLIGHT path and fault isolation of the full run (Parts B-I, summary, packaging), executed from the notebook's
own cells on synthetic UA-DETRAC / VS13 data with a fake `ultralytics` module. No Kaggle data, no GPU, no torch."""
import json
import sys
import types
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

FW, FH, NF = 320, 192, 60                      # synthetic UA-DETRAC frame size and sequence length
VS13_CARS = {"CitroenC4Picasso": 4.47, "OpelInsignia": 4.83, "Mazda3": 4.46, "Peugeot3008": 4.37, "Peugeot208": 3.96}


# ----------------------------------------------------------------------------- fake ultralytics (bright-blob detector)
class _T:
    def __init__(self, a):
        self.a = np.asarray(a, float)

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class _Boxes:
    def __init__(self, rows):
        r = np.asarray(rows, float).reshape(-1, 6)
        self.xyxy, self.conf, self.cls, self._n = _T(r[:, :4]), _T(r[:, 4]), _T(r[:, 5]), len(r)

    def __len__(self):
        return self._n


class FakeYOLO:
    """Boxes = connected components of bright pixels. COCO weights (yolov8s.pt) report class 2 (car), others class 0."""
    loaded = []

    def __init__(self, path):
        self.path = str(path)
        FakeYOLO.loaded.append(Path(self.path).name)

    def predict(self, frames, imgsz=640, conf=0.25, classes=None, **kw):
        cls = 2 if Path(self.path).name == "yolov8s.pt" else 0
        out = []
        for fr in frames:
            m = (cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) > 170).astype(np.uint8)
            _, _, stats, _ = cv2.connectedComponentsWithStats(m)
            rows = [[x, y, x + w, y + h, 0.9, cls] for x, y, w, h, a in stats[1:] if a >= 40]
            if classes is not None:
                rows = [r for r in rows if r[5] in classes]
            out.append(types.SimpleNamespace(boxes=_Boxes(rows)))
        return out

    def train(self, **kw):
        raise AssertionError("no detector training in tests")

    def val(self, **kw):
        raise AssertionError("no Dhaka-AI evaluation in tests")


# ----------------------------------------------------------------------------- synthetic datasets
def _noise_bg(rng, h, w, level=80):
    return np.clip(level + rng.normal(0, 4, (h, w, 3)), 0, 255).astype(np.uint8)


def write_detrac_seq(img_root, xml_dir, name, rng):
    """3 vehicles: two go down, one goes up through y = 0.6 * FH; an ignore region in the top-left corner."""
    specs = [(1, 40, 0.0, 3.0, 34, 22, "car", 1), (2, 150, 0.0, 3.5, 40, 26, "bus", 8), (3, 250, 165.0, -3.0, 30, 20, "van", 4)]
    d = img_root / name
    d.mkdir(parents=True)
    frames_xml = []
    for f in range(1, NF + 1):
        img = _noise_bg(rng, FH, FW)
        targets = []
        for tid, x, y0, vy, w, h, vt, first in specs:
            if f < first:
                continue
            y = y0 + vy * (f - first)
            if y < 0 or y + h > FH:
                continue
            cv2.rectangle(img, (x, int(y)), (x + w - 1, int(y) + h - 1), (235, 235, 235), -1)
            targets.append(f'<target id="{tid}"><box left="{x}" top="{int(y)}" width="{w}" height="{h}"/>'
                           f'<attribute vehicle_type="{vt}"/></target>')
        cv2.imwrite(str(d / f"img{f:05d}.jpg"), img)
        frames_xml.append(f'<frame density="{len(targets)}" num="{f}"><target_list>{"".join(targets)}</target_list></frame>')
    xml = (f'<sequence name="{name}"><sequence_attribute camera_state="unstable" sence_weather="sunny"/>'
           f'<ignored_region><box left="0" top="0" width="20" height="20"/></ignored_region>{"".join(frames_xml)}</sequence>')
    (xml_dir / f"{name}.xml").write_text(xml)


def write_vs13_video(path, speed_kmh, length_m, fps=30.0, w=80, h=30, W=320, H=180):
    """one car passing side-on: px/frame = v * (w / L) / fps"""
    rng = np.random.default_rng(int(speed_kmh))
    vpx = speed_kmh / 3.6 * w / length_m / fps
    n = int((W + w) / vpx) + 6
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for k in range(n):
        img = _noise_bg(rng, H, W, 70)
        x1 = int(round(-w + vpx * k))
        cv2.rectangle(img, (max(0, x1), 80), (min(W - 1, x1 + w - 1), 80 + h - 1), (240, 240, 240), -1) if x1 + w > 0 and x1 < W else None
        wr.write(img)
    wr.release()


def make_input(root, n_train=4, n_test=4):
    rng = np.random.default_rng(7)
    ua = root / "input" / "ua-detrac"
    imgs = ua / "DETRAC-Images"
    tr_xml = ua / "DETRAC-Train-Annotations-XML" / "DETRAC-Train-Annotations-XML"      # doubly nested, as on Kaggle
    te_xml = ua / "DETRAC-Test-Annotations-XML" / "DETRAC-Test-Annotations-XML"
    tr_xml.mkdir(parents=True)
    te_xml.mkdir(parents=True)
    for k in range(n_train):
        write_detrac_seq(imgs, tr_xml, f"MVI_{20011 + k}", rng)
    for k in range(n_test):
        write_detrac_seq(imgs, te_xml, f"MVI_{39031 + k}", rng)
    vs = root / "input" / "vs13-dataset"
    for car, L in VS13_CARS.items():
        (vs / car).mkdir(parents=True)
        for spd in (45, 60, 75):
            write_vs13_video(vs / car / f"{car}_{spd}.mp4", spd, L)
    (root / "input" / "dhaka-dataset").mkdir()                       # present but unused (Part A is not run here)


# ----------------------------------------------------------------------------- notebook runner
def code_cells(nb):
    return [("".join(c["source"]), c.get("metadata", {}).get("tags", [])) for c in nb["cells"] if c["cell_type"] == "code"]


def run_tags(nb, ns, tags):
    n = 0
    for src, t in code_cells(nb):
        if set(t) & set(tags):
            exec(compile(src, f"<{t[0]}:{src.splitlines()[0][:40]}>", "exec"), ns)
            n += 1
    assert n, f"no cells tagged {tags}"


@pytest.fixture
def env(nb, tmp_path, monkeypatch):
    """Part 0 + run control + core + pipeline library executed against synthetic data in tmp_path."""
    make_input(tmp_path)
    fake = types.ModuleType("ultralytics")
    fake.YOLO = FakeYOLO
    monkeypatch.setitem(sys.modules, "ultralytics", fake)
    monkeypatch.chdir(tmp_path)
    FakeYOLO.loaded.clear()
    ns = {"__name__": "__main__"}
    run_tags(nb, ns, ["setup", "paths", "config"])
    assert ns["HAS_CUDA"] is False and ns["CFG"]["device"] == "cpu"
    assert len(ns["SEQ_DIRS"]) == 8 and ns["CFG"]["vs13_root"] is not None
    ns["CFG"].update(cpu_bench_frames=8, bench_frames=30)
    run_tags(nb, ns, ["runctl", "core", "camcfg", "pipeline", "mog2"])
    return ns


def results(ns):
    return json.loads(ns["RESULTS_JSON"].read_text())


# ----------------------------------------------------------------------------- tests
def test_preflight_runs_parts_B_to_I(nb, env):
    ns = env
    run_tags(nb, ns, ["preflight"])
    assert ns["PREFLIGHT"] is True
    rep = ns["PF_REPORT"]
    assert set(rep["metrics"]) == set("CDEFGHI")
    assert rep["eval_seqs"] == ["MVI_39031", "MVI_39032"] and len(rep["tune_seqs"]) == 2
    assert rep["vs13_train"] == ["CitroenC4Picasso"] and rep["vs13_test"] == ["Peugeot208"]
    assert rep["metrics"]["E"]["A2_MOTA"] > 0.5                      # the fake detector is near perfect
    assert np.isfinite(rep["metrics"]["F"]["A4_MAE"])
    assert rep["metrics"]["I"]["viva_seq"] == "MVI_39032"

    pf, work = ns["PF_ROOT"], ns["WORK"]
    assert (pf / "preflight_report.json").exists() and (pf / "outputs" / "demo" / "MVI_39031_annotated.mp4").stat().st_size > 1000
    assert (pf / "configs" / "tracker.yaml").exists() and (pf / "configs" / "vs13_calib.yaml").exists()
    assert len(pd.read_csv(pf / "outputs" / "D_tracker_tuning_log.csv")) == 2                  # 2 tuning trials
    assert sorted(pd.read_csv(pf / "outputs" / "vs13_raw_speeds.csv").vehicle.unique()) == ["CitroenC4Picasso", "Peugeot208"]
    assert any((pf / "cache").glob("dets_yolov8s_*_150.npz")) or any((pf / "cache").glob("dets_yolov8s_*_60.npz"))
    assert (pf / "data" / "detrac_yolo" / "data.yaml").exists()
    # nothing leaks into the full run's folders, the viva line override is undone, the ledger is untouched
    assert not (work / "configs" / "tracker.yaml").exists() and not (work / "outputs" / "A2_mot_summary.csv").exists()
    assert not list((work / "cache").glob("*.npz"))
    assert ns["PCFG"]["counting"]["line_overrides"] == {} and ns["DIRS"]["root"] == work
    assert ns["read_ledger"]() == {}
    assert set(FakeYOLO.loaded) == {"yolov8s.pt"}                    # only the COCO model, no training
    r = results(ns)
    assert r["parts"]["preflight"]["status"] == "OK" and r["parts"]["0"]["status"] == "OK"


def test_preflight_failure_stops_with_traceback(nb, env, capsys):
    ns = env
    def broken(ctx, params, baseline_df=None):
        raise ValueError("synthetic bug in part E")
    ns["part_E"] = broken
    with pytest.raises(ValueError, match="synthetic bug"):
        run_tags(nb, ns, ["preflight"])
    out = capsys.readouterr().out
    assert "Traceback (most recent call last)" in out and "synthetic bug in part E" in out
    r = results(ns)
    assert r["parts"]["preflight"]["status"] == "FAILED" and "synthetic bug" in r["parts"]["preflight"]["error"]
    assert ns["DIRS"]["root"] == ns["WORK"]                          # use_root restored even after the failure


def _full_run(nb, ns):
    ns["CFG"].update(n_tune_seqs=2, n_test_seqs=3, min_test_seqs=3, tune_trials=2)
    ns["DETRAC_BEST"].write_bytes(b"fake detector")                 # Part B: training skipped (as with RESTORE_FROM)
    run_tags(nb, ns, ["part_b", "run"])
    return results(ns)


def test_full_run_isolates_a_failing_part_C(nb, env, capsys):
    ns = env
    def broken(ctx):
        raise RuntimeError("forced failure in Part C")
    ns["part_C"] = broken
    r = _full_run(nb, ns)
    out = capsys.readouterr().out
    assert "Traceback (most recent call last)" in out and "continuing with the next part" in out

    P = r["parts"]
    assert P["C"]["status"] == "FAILED" and P["C"]["error"] == "RuntimeError: forced failure in Part C"
    assert "forced failure" in P["C"]["traceback"]
    for p in ["B", "D", "E", "F", "G", "H", "I", "summary", "package"]:
        assert P[p]["status"] == "OK", (p, P[p])
        assert P[p]["wall_min"] >= 0
    assert P["E"]["metrics"]["A2_MOTA"] > 0.5 and P["E"]["metrics"]["A3_BASE"] is None    # baseline columns empty
    assert P["I"]["metrics"]["viva_seq"] == "MVI_39034"                                     # unseen by Part E
    assert P["H"]["metrics"]["KAGGLE_CPU_FPS"] > 0 and P["H"]["metrics"]["A5_FPS"] is None  # no GPU here

    work = ns["WORK"]
    summ = pd.read_csv(work / "outputs" / "summary.csv")
    res = dict(zip(summ.id + ":" + summ.part, summ.result))
    assert res["F1:C"] == "FAILED-TO-RUN"                                                   # the failed MOG2 baseline
    assert res["A1:A"] == "FAILED-TO-RUN"                                                   # Part A was not run here
    assert res["A3:E"] in ("PASS", "FAIL")
    assert summ.set_index("id").loc["A4", "result"] in ("PASS", "FAIL")
    md = (work / "outputs" / "summary.md").read_text(encoding="utf-8")
    assert "FAILED: RuntimeError: forced failure in Part C" in md and "GPU-hour ledger" in md
    assert pd.read_csv(work / "outputs" / "part_times.csv").set_index("part").loc["C", "status"] == "FAILED"

    with zipfile.ZipFile(work / "restore_pack.zip") as z:
        names = set(z.namelist())
    assert {"outputs/detrac_best.pt", "configs/tracker.yaml", "configs/vs13_calib.yaml", "configs/project.yaml",
            "outputs/vs13_raw_speeds.csv", "report/results.json"} <= names
    assert any(n.startswith("cache/dets_detrac_best_") for n in names)
    with zipfile.ZipFile(work / "outputs.zip") as z:
        assert "summary.md" in z.namelist() and "results.json" in z.namelist()


def test_time_budget_skips_to_summary(nb, env):
    ns = env
    ns["CFG"]["time_budget_h"] = 0.0                                 # budget already used up
    r = _full_run(nb, ns)
    P = r["parts"]
    assert P["B"]["status"] == "OK"                                  # required parts are never skipped
    for p in "CDEFGHI":
        assert P[p]["status"] == "SKIPPED_TIME", (p, P[p])
    assert P["summary"]["status"] == "OK" and P["package"]["status"] == "OK"
    assert (ns["WORK"] / "restore_pack.zip").exists()
    assert set(pd.read_csv(ns["WORK"] / "outputs" / "summary.csv").query("id in ['A2', 'A3', 'A4']").result) == {"FAILED-TO-RUN"}
