"""PREFLIGHT path, fault isolation of the full run (Parts B-I, summary, packaging) and FAST MODE (restore pack), executed
from the notebook's own cells on synthetic UA-DETRAC / VS13 / Dhaka-AI data with a fake `ultralytics` module.
No Kaggle data, no GPU, no torch."""
import copy
import json
import sys
import types
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

from conftest import set_restore_from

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
    validated = []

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
        """fake Dhaka-AI test evaluation (Part A.6): AP@0.5 = 0.6 for every class"""
        FakeYOLO.validated.append(Path(self.path).name)
        n = len(yaml.safe_load(Path(kw["data"]).read_text())["names"])
        box = types.SimpleNamespace(ap_class_index=np.arange(n), ap50=np.full(n, 0.6), map50=0.6)
        return types.SimpleNamespace(box=box)


# ----------------------------------------------------------------------------- synthetic datasets
def _noise_bg(rng, h, w, level=80):
    return np.clip(level + rng.normal(0, 4, (h, w, 3)), 0, 255).astype(np.uint8)


def write_detrac_seq(img_root, xml_dir, name, rng, static=False):
    """3 vehicles: two go down, one goes up through y = 0.6 * FH; an ignore region in the top-left corner.
    static=True: one parked car only (no vehicle ever crosses a horizontal line)."""
    specs = [(1, 40, 0.0, 3.0, 34, 22, "car", 1), (2, 150, 0.0, 3.5, 40, 26, "bus", 8), (3, 250, 165.0, -3.0, 30, 20, "van", 4)]
    if static:
        specs = [(1, 120, 20.0, 0.0, 34, 22, "car", 1)]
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
    write_detrac_seq(imgs, te_xml, f"MVI_{39031 + n_test}", rng, static=True)        # unseen + no line crossing
    vs = root / "input" / "vs13-dataset"
    for car, L in VS13_CARS.items():
        (vs / car).mkdir(parents=True)
        for spd in (45, 60, 75):
            write_vs13_video(vs / car / f"{car}_{spd}.mp4", spd, L)
    write_dhaka(root / "input" / "dhaka-dataset", rng)                # Part A (fast mode: A1 evaluation only)


def write_dhaka(root, rng, n=30):
    """tiny Pascal-VOC set: 2 classes (rickshaw, bus) so the split / YOLO export / A1 table have real content"""
    (root / "images").mkdir(parents=True)
    (root / "annotations").mkdir()
    for k in range(n):
        img = _noise_bg(rng, 120, 160)
        cv2.imwrite(str(root / "images" / f"d{k:03d}.jpg"), img)
        objs = "".join(f"<object><name>{c}</name><bndbox><xmin>{10 + 30 * j}</xmin><ymin>20</ymin><xmax>{35 + 30 * j}</xmax>"
                       f"<ymax>60</ymax></bndbox></object>" for j, c in enumerate(["rickshaw"] * 3 + (["bus"] if k % 3 == 0 else [])))
        (root / "annotations" / f"d{k:03d}.xml").write_text(
            f"<annotation><filename>d{k:03d}.jpg</filename><size><width>160</width><height>120</height></size>{objs}</annotation>")


# ----------------------------------------------------------------------------- notebook runner
def code_cells(nb):
    return [("".join(c["source"]), c.get("metadata", {}).get("tags", [])) for c in nb["cells"] if c["cell_type"] == "code"]


def with_restore(nb, value):
    """copy of the notebook whose Part 0 has RESTORE_FROM = value"""
    nb2 = copy.deepcopy(nb)
    for c in nb2["cells"]:
        if "paths" in c.get("metadata", {}).get("tags", []):
            c["source"] = set_restore_from("".join(c["source"]), value)
    return nb2


def run_tags(nb, ns, tags):
    n = 0
    for src, t in code_cells(nb):
        if set(t) & set(tags):
            exec(compile(src, f"<{t[0]}:{src.splitlines()[0][:40]}>", "exec"), ns)
            n += 1
    assert n, f"no cells tagged {tags}"


def start(nb, tmp_path, monkeypatch, restore_from=None, pre=None):
    """Part 0 + run control + core + pipeline library executed against synthetic data in tmp_path.
    pre: variables set before Part 0, as the VIVA cell at the top of the notebook does."""
    if not (tmp_path / "input").exists():
        make_input(tmp_path)
    fake = types.ModuleType("ultralytics")
    fake.YOLO = FakeYOLO
    monkeypatch.setitem(sys.modules, "ultralytics", fake)
    monkeypatch.chdir(tmp_path)
    FakeYOLO.loaded.clear()
    FakeYOLO.validated.clear()
    ns = {"__name__": "__main__", **(pre or {})}
    run_tags(with_restore(nb, restore_from), ns, ["setup", "paths", "config"])
    assert ns["HAS_CUDA"] is False and ns["CFG"]["device"] == "cpu"
    assert len(ns["SEQ_DIRS"]) == 9 and ns["CFG"]["vs13_root"] is not None
    ns["CFG"].update(cpu_bench_frames=8, bench_frames=30)
    run_tags(nb, ns, ["runctl", "core", "camcfg", "pipeline", "mog2"])
    return ns


@pytest.fixture
def env(nb, tmp_path, monkeypatch):
    return start(nb, tmp_path, monkeypatch)


def results(ns):
    return json.loads(ns["RESULTS_JSON"].read_text())


# ----------------------------------------------------------------------------- tests
def test_preflight_runs_parts_B_to_I(nb, env):
    ns = env
    run_tags(nb, ns, ["preflight"])
    assert ns["PREFLIGHT"] is True and ns["FAST_MODE"] is False
    rep = ns["PF_REPORT"]
    assert set(rep["metrics"]) == set("CDEFGHI")
    assert rep["eval_seqs"] == ["MVI_39031", "MVI_39032"] and len(rep["tune_seqs"]) == 2
    assert rep["vs13_train"] == ["CitroenC4Picasso", "OpelInsignia"] and rep["vs13_test"] == ["Peugeot208"]
    assert rep["metrics"]["E"]["A2_MOTA"] > 0.5                      # the fake detector is near perfect
    assert np.isfinite(rep["metrics"]["F"]["A4_MAE"])
    assert rep["metrics"]["I"]["viva_seq"] == "MVI_39033"           # unseen, most GT crossings (first on ties)
    assert rep["metrics"]["I"]["true_crossings"] > 0

    pf, work = ns["PF_ROOT"], ns["WORK"]
    assert (pf / "preflight_report.json").exists() and (pf / "outputs" / "demo" / "MVI_39031_annotated.mp4").stat().st_size > 1000
    assert (pf / "configs" / "tracker.yaml").exists() and (pf / "configs" / "vs13_calib.yaml").exists()
    assert len(pd.read_csv(pf / "outputs" / "D_tracker_tuning_log.csv")) == 2                  # 2 tuning trials
    assert sorted(pd.read_csv(pf / "outputs" / "vs13_speeds_v3.csv").vehicle.unique()) == ["CitroenC4Picasso", "OpelInsignia", "Peugeot208"]
    assert yaml.safe_load((pf / "configs" / "vs13_calib.yaml").read_text())["estimator"] == "v3"
    assert len(list((pf / "cache" / "vs13").glob("*.npz"))) == 9                                # 3 cars x 3 videos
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
    assert P["I"]["metrics"]["viva_seq"] == "MVI_39034"                     # unseen by Part E, crossings (39035 has none)
    cand = pd.read_csv(ns["WORK"] / "outputs" / "I_viva_candidates.csv")
    assert list(cand.seq) == ["MVI_39034", "MVI_39035"] and list(cand.gt_crossings) == [3, 0]
    assert P["H"]["metrics"]["KAGGLE_CPU_FPS"] > 0 and P["H"]["metrics"]["A5_FPS"] is None  # no GPU here

    work = ns["WORK"]
    summ = pd.read_csv(work / "outputs" / "summary.csv")
    res = dict(zip(summ.id + ":" + summ.part, summ.result))
    assert res["F1:C"] == "FAILED-TO-RUN"                                                   # the failed MOG2 baseline
    assert res["A1:A"] == "FAILED-TO-RUN"                                                   # Part A was not run here
    a3 = summ[summ.id == "A3"].set_index("target").result
    assert a3[">= 0.90"] in ("PASS", "FAIL") and a3["report"] == "REPORTED"              # mean + totals rows
    assert summ.set_index("id").loc["A4", "result"] in ("PASS", "FAIL")
    md = (work / "outputs" / "summary.md").read_text(encoding="utf-8")
    assert "FAILED: RuntimeError: forced failure in Part C" in md and "GPU-hour ledger" in md
    assert pd.read_csv(work / "outputs" / "part_times.csv").set_index("part").loc["C", "status"] == "FAILED"

    with zipfile.ZipFile(work / "restore_pack.zip") as z:
        names = set(z.namelist())
    assert {"outputs/detrac_best.pt", "configs/tracker.yaml", "configs/vs13_calib.yaml", "configs/project.yaml",
            "outputs/vs13_speeds_v3.csv", "report/results.json"} <= names
    assert any(n.startswith("cache/vs13/") for n in names)
    assert any(n.startswith("cache/dets_detrac_best_") for n in names)
    with zipfile.ZipFile(work / "outputs.zip") as z:
        assert "summary.md" in z.namelist() and "results.json" in z.namelist()

    # final: no RUNNING rows, laptop A5 row from the config, report assets
    assert "RUNNING" not in md and "RUNNING" not in set(pd.read_csv(work / "outputs" / "part_times.csv").status)
    assert not summ.part_status.astype(str).str.contains("RUNNING").any()
    lap = summ[summ.part == "laptop"].iloc[0]
    assert lap.value == pytest.approx(2.83) and lap.result == "REPORTED" and "i5-8365U" in lap.metric
    rep = work / "outputs" / "report"
    for n in ["final_results_table.md", "final_results_table.csv", "limitations.md", "fig2_counting_line_example.png",
              "fig3_mot_and_counts.png", "fig4_A4_speed_scatter_and_errors.png", "fig5_vs13_tracks.png", "fig6_mog2_vs_yolo_counts.png"]:
        assert (rep / n).exists() and (rep / n).stat().st_size > 0, n
    assert r["parts"]["report"]["metrics"]["missing_figures"] == ["fig1_A1_per_class_AP.png"]       # Part A not run here
    ft = pd.read_csv(rep / "final_results_table.csv")
    assert list(ft.columns) == ["id", "metric", "value", "target", "result"] and {"A1", "A2", "A3", "A4", "A5", "F1", "C"} <= set(ft.id)
    lim = (rep / "limitations.md").read_text(encoding="utf-8")
    assert "ID switches" in lim and "2.83 FPS" in lim and "over-counts" in lim and "car lengths" in lim.lower()
    with zipfile.ZipFile(work / "report_assets.zip") as z:
        assert "limitations.md" in z.namelist() and "fig6_mog2_vs_yolo_counts.png" in z.namelist()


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


# ----------------------------------------------------------------------------- v3: fast mode, viva line choice
def make_restore_pack(root, tracker):
    """restore_pack.zip as Kaggle unzips it, nested one level deeper than the notebook expects; it carries a stale
    v2 vs13_calib.yaml and v2 raw speeds that must NOT be restored, and a cache sub-folder that must be"""
    pack = root / "traffic-restore-pack" / "restore_pack"
    for d in ["outputs", "configs", "cache/vs13", "report"]:
        (pack / d).mkdir(parents=True)
    (pack / "outputs" / "dhaka_best.pt").write_bytes(b"dhaka")
    (pack / "outputs" / "detrac_best.pt").write_bytes(b"detrac")
    (pack / "outputs" / "train_ledger.json").write_text(json.dumps({"dhaka_ai": 1.05, "ua_detrac": 0.73}))
    (pack / "outputs" / "vs13_raw_speeds.csv").write_text("video,vehicle,speed,raw_kmh\n")
    (pack / "configs" / "tracker.yaml").write_text(yaml.safe_dump(tracker))
    (pack / "configs" / "vs13_calib.yaml").write_text("mode: scale\na: 9.02\nb: 0.0\n")
    np.savez_compressed(pack / "cache" / "vs13" / "dummy.npz", x=np.zeros(1))
    return root / "traffic-restore-pack"


def test_fast_mode_skips_training_preflight_and_tuning(nb, tmp_path, monkeypatch):
    tracker = dict(high=0.5, low=0.1, new=0.6, match_iou=0.3, second_iou=0.5, buffer=30, min_len=3)
    make_input(tmp_path)
    pack = make_restore_pack(tmp_path / "input", tracker)
    ns = start(nb, tmp_path, monkeypatch, restore_from=pack)
    work = ns["WORK"]
    assert ns["FAST_MODE"] is True and ns["RESTORED_DHAKA"]
    assert ns["DETRAC_BEST"].read_bytes() == b"detrac" and (work / "cache" / "vs13" / "dummy.npz").exists()
    assert not (work / "configs" / "vs13_calib.yaml").exists() and not (work / "outputs" / "vs13_raw_speeds.csv").exists()
    assert ns["read_ledger"]() == {"dhaka_ai": 1.05, "ua_detrac": 0.73}

    run_tags(nb, ns, ["preflight"])
    assert ns["PREFLIGHT"] is False and "preflight" not in results(ns)["parts"]
    ns["CFG"].update(n_tune_seqs=2, n_test_seqs=3, min_test_seqs=3)
    run_tags(nb, ns, ["part_a", "part_b", "run"])
    P = results(ns)["parts"]
    for p in ["A", "B", "C", "D", "E", "F", "G", "H", "I", "summary", "package"]:
        assert P[p]["status"] == "OK", (p, P[p])
    assert P["A"]["metrics"]["A1_MAP"] == pytest.approx(0.6) and "trained_hours" not in P["A"]["metrics"]
    assert "trained_hours" not in P["B"]["metrics"]
    assert P["D"]["metrics"]["source"] == "reused (fast mode)"
    assert not (work / "outputs" / "D_tracker_tuning_log.csv").exists()
    assert yaml.safe_load((work / "configs" / "tracker.yaml").read_text()) == tracker
    assert yaml.safe_load((work / "configs" / "vs13_calib.yaml").read_text())["estimator"] == "v3"
    assert ns["read_ledger"]() == {"dhaka_ai": 1.05, "ua_detrac": 0.73}               # nothing trained
    assert FakeYOLO.validated == ["dhaka_best.pt"]                                    # A1 evaluated again
    assert results(ns)["run"]["mode"] == "FAST"
    assert "Mode: FAST" in (work / "outputs" / "summary.md").read_text(encoding="utf-8")
    assert not (work / "preflight").exists()
    assert (work / "outputs" / "report" / "fig1_A1_per_class_AP.png").exists()                    # A1 re-evaluated


def test_viva_warns_when_no_vehicle_crosses(nb, env, capsys):
    ns = env
    ns["detrac_index"]()
    ns["DIRS"]["configs"].joinpath("tracker.yaml").write_text(yaml.safe_dump(dict(ns["CFG"]["tracker"])))
    res = ns["viva"]("MVI_39035", weights="yolov8s.pt", render=False)
    assert res["n_true"] == 0 and np.isnan(res["count_accuracy"])
    assert "WARNING: no annotated vehicle crosses this line" in capsys.readouterr().out
    ctx = ns["make_ctx"]("t", "yolov8s.pt", [], ["MVI_39031"])
    seq, line, n, k = ns["pick_viva_seq"](ctx)
    assert seq != "MVI_39035" and n == 3 and k == 4                                   # 39032-39035 considered
    assert not {"MVI_39032", "MVI_39033", "MVI_39034"} & set(ns["PCFG"]["counting"]["line_overrides"])  # candidates leave no override


# ----------------------------------------------------------------------------- final: VIVA_ONLY session
def test_viva_only_runs_viva_and_skips_everything_else(nb, tmp_path, monkeypatch, capsys):
    """the live-viva path: restore pack (v3 calibration) + VIVA cell inputs; a TRAIN-split sequence, a line no vehicle
    crosses (warning), a VS13 video of a TRAINING car given by file name in another letter case"""
    tracker = dict(high=0.5, low=0.1, new=0.6, match_iou=0.3, second_iou=0.5, buffer=30, min_len=3)
    make_input(tmp_path)
    pack = make_restore_pack(tmp_path / "input", tracker)
    calib = next(pack.rglob("vs13_calib.yaml"))
    calib.write_text(yaml.safe_dump(dict(estimator="v3", method="cross", mode="scale", coef={"cross": [1.0, 0.0]})))
    pre = dict(VIVA_SEQ="MVI_20011", VIVA_LINE=[[0, 5], [320, 5]], VIVA_VS13="CITROENC4PICASSO_45.MP4", VIVA_ONLY=True)
    ns = start(nb, tmp_path, monkeypatch, restore_from=pack, pre=pre)
    assert ns["VIVA_ONLY"] is True and (ns["WORK"] / "configs" / "vs13_calib.yaml").exists()    # v3 calibration restored
    run_tags(nb, ns, ["viva_run", "preflight", "part_a", "part_b", "run"])
    out = capsys.readouterr().out
    r = results(ns)
    assert r["run"]["mode"] == "VIVA_ONLY" and r["parts"]["viva"]["status"] == "OK"
    assert set(r["parts"]) == {"0", "viva"}                                       # nothing else ran
    m = r["parts"]["viva"]["metrics"]
    assert m["viva_seq"] == "MVI_20011" and m["true_crossings"] == 0 and m["count_accuracy"] is None
    assert "WARNING: no annotated vehicle crosses this line" in out and "TRAINING-split sequence" in out
    assert "TRAINING car of the VS13 calibration" in out and "elapsed: viva()" in out and "limit 15" in out
    assert abs(m["vs13_est_kmh"] - 45) / 45 < 0.05 and m["vs13_true_kmh"] == 45
    v = ns["WORK"] / "outputs"
    for f in ["viva/MVI_20011_annotated.mp4", "viva/MVI_20011_frame.png", "viva/MVI_20011_tracks.csv", "viva/MVI_20011_mot.csv",
              "MVI_20011_line.png"]:
        assert (v / f).exists(), f
    assert not (v / "summary.md").exists() and not (ns["WORK"] / "restore_pack.zip").exists()
    assert ns["read_ledger"]() == {"dhaka_ai": 1.05, "ua_detrac": 0.73} and FakeYOLO.validated == []

    # defaults (no inputs): the unseen test sequence with the most crossings and the test car's first video
    res = ns["run_viva_only"]()
    assert res["metrics"]["true_crossings"] > 0 and res["metrics"]["viva_seq"].startswith("MVI_390")
    assert "Peugeot208" in res["metrics"]["vs13_video"]
