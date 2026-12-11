"""Laptop CPU throughput benchmark for A5 (Project 2: Mixed-Traffic Analytics).

Runs detector + tracker + line counter frame by frame (streaming, batch 1) on a video file or an
image folder and prints the end-to-end FPS together with the CPU model and thread count.

The tracker and counter are NOT re-implemented here: they are loaded from the core-library cells
(tagged "core") of the newest notebooks/traffic_analytics_v*.ipynb, so the benchmark runs exactly
the code that the notebook evaluates. Nothing here depends on Kaggle.

Usage (Windows PowerShell, from the repo root):
    pip install ultralytics opencv-python numpy scipy pandas matplotlib
    python scripts/laptop_fps.py --weights C:/path/to/dhaka_best.pt --source C:/path/to/video.mp4 --frames 300
"""
import argparse
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
DEFAULT_TRACKER = dict(high=0.5, low=0.1, new=0.6, match_iou=0.3, second_iou=0.5, buffer=30, min_len=5)


def latest_notebook():
    final = REPO / "notebooks" / "traffic_analytics_final.ipynb"      # the submitted version wins over v1..vN
    if final.exists():
        return final
    nbs = sorted((REPO / "notebooks").glob("traffic_analytics_v*.ipynb"),
                 key=lambda p: int(re.search(r"_v(\d+)\.ipynb$", p.name).group(1)))
    if not nbs:
        sys.exit("no notebooks/traffic_analytics_v*.ipynb found; pass --notebook")
    return nbs[-1]


def quiet_ultralytics():
    """drop Ultralytics' repeated "'half' is deprecated" log line (output only; the measurement is unchanged)"""
    import logging
    import warnings

    class _DropDeprecated(logging.Filter):
        def filter(self, record):
            return "deprecated" not in record.getMessage()
    try:
        from ultralytics.utils import LOGGER
        for h in [LOGGER] + list(LOGGER.handlers):
            h.addFilter(_DropDeprecated())
    except Exception:
        pass
    warnings.filterwarnings("ignore", message=".*deprecated.*")


def load_core(notebook):
    """Execute the notebook cells tagged 'core' and return their namespace."""
    os.environ.setdefault("MPLBACKEND", "Agg")
    nb = json.loads(Path(notebook).read_text(encoding="utf-8"))
    ns = {"__name__": "traffic_core"}
    n = 0
    for c in nb["cells"]:
        if c["cell_type"] == "code" and "core" in c.get("metadata", {}).get("tags", []):
            exec(compile("".join(c["source"]), f"{Path(notebook).name}[core]", "exec"), ns)
            n += 1
    if n == 0:
        sys.exit(f"{notebook} has no cells tagged 'core'")
    return ns


def cpu_model():
    try:
        if platform.system() == "Windows":
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        if platform.system() == "Darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def frame_source(source, cv2):
    """Yield BGR frames from a video file or an image folder."""
    p = Path(source)
    if p.is_dir():
        for f in sorted(x for x in p.iterdir() if x.suffix.lower() in IMG_EXT):
            img = cv2.imread(str(f))
            if img is not None:
                yield img
    else:
        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            sys.exit(f"cannot open video {p}")
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            yield fr
        cap.release()


class FakeDetector:
    """Stand-in for YOLO (used by the smoke test, --fake-detector): one bright blob per frame."""
    names = {0: "car"}

    def __call__(self, frame, np, cv2):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ys, xs = np.where(g > 200)
        if len(xs) == 0:
            return np.zeros((0, 6))
        return np.array([[xs.min(), ys.min(), xs.max(), ys.max(), 0.9, 0]], float)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", help="path to dhaka_best.pt (or any YOLO .pt)")
    ap.add_argument("--source", required=True, help="video file or folder of images")
    ap.add_argument("--frames", type=int, default=300, help="frames to time (after warm-up)")
    ap.add_argument("--warmup", type=int, default=10, help="untimed warm-up frames")
    ap.add_argument("--imgsz", type=int, default=640, help="detector input size (notebook: 640 Dhaka-AI, 800 UA-DETRAC)")
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--threads", type=int, default=None, help="torch.set_num_threads (default: torch's choice)")
    ap.add_argument("--line", type=str, default=None, help="counting line x1,y1,x2,y2 in pixels (default: horizontal at 60%% height)")
    ap.add_argument("--tracker-yaml", type=str, default=None, help="tuned tracker params (configs/tracker.yaml from Kaggle)")
    ap.add_argument("--notebook", type=str, default=None, help="notebook to load the core library from (default: newest version)")
    ap.add_argument("--out", type=str, default=None, help="optional JSON file for the result")
    ap.add_argument("--fake-detector", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)

    core = load_core(a.notebook or latest_notebook())
    np, cv2 = core["np"], core["cv2"]

    params = dict(DEFAULT_TRACKER)
    if a.tracker_yaml:
        import yaml
        params.update(yaml.safe_load(Path(a.tracker_yaml).read_text()))

    torch_threads = None
    if a.fake_detector:
        det = FakeDetector()
        names = det.names
        detect = lambda fr: det(fr, np, cv2)
        weights_name = "fake-detector"
    else:
        if not a.weights or not Path(a.weights).exists():
            sys.exit(f"--weights not found: {a.weights}")
        import torch
        if a.threads:
            torch.set_num_threads(a.threads)
        torch_threads = torch.get_num_threads()
        from ultralytics import YOLO
        quiet_ultralytics()
        model = YOLO(a.weights)
        names = model.names

        def detect(fr):
            r = model.predict(fr, imgsz=a.imgsz, conf=a.conf, iou=0.6, device="cpu", half=False, verbose=False)[0]
            b = r.boxes
            if not len(b):
                return np.zeros((0, 6))
            return np.concatenate([b.xyxy.numpy(), b.conf.numpy()[:, None], b.cls.numpy()[:, None]], 1)
        weights_name = Path(a.weights).name

    class_names = [names[i] for i in sorted(names)]
    tracker = core["ByteTrackLite"](**{k: params[k] for k in core["TRACKER_KEYS"]})
    counter, events = None, []

    frames = frame_source(a.source, cv2)
    n_total = a.warmup + a.frames
    done, t0, W, H = 0, None, None, None
    for fr in frames:
        if done == a.warmup:
            t0 = time.perf_counter()                       # timing starts after warm-up
        if counter is None:
            H, W = fr.shape[:2]
            if a.line:
                x1, y1, x2, y2 = [float(v) for v in a.line.split(",")]
                line = [[x1, y1], [x2, y2]]
            else:
                line = [[0.0, 0.6 * H], [float(W), 0.6 * H]]
            counter = core["VirtualCounter"](dict(mode="line", line=line, direction_names=dict(pos="down", neg="up")))
        d = detect(fr)
        tracker.update(d, done + 1)
        for t in tracker.tracks:
            if t.tsu == 0:                                 # matched in this frame
                f, x1, y1, x2, y2, conf, cls = tracker.history[t.id][-1]
                ev = counter.update(t.id, ((x1 + x2) / 2, y2), f)
                if ev and done >= a.warmup:
                    events.append(ev)
        done += 1
        if done >= n_total:
            break
    if t0 is None or done <= a.warmup:
        sys.exit(f"source has only {done} frames; need more than --warmup {a.warmup}")
    elapsed = time.perf_counter() - t0
    timed = done - a.warmup

    res = dict(
        fps_end_to_end=round(timed / elapsed, 2), frames_timed=timed, seconds=round(elapsed, 2),
        cpu_model=cpu_model(), logical_cpus=os.cpu_count(), torch_threads=torch_threads,
        weights=weights_name, imgsz=a.imgsz, frame_size=[W, H], crossings=len(events),
        classes=len(class_names), python=platform.python_version(), os=f"{platform.system()} {platform.release()}",
    )
    print(json.dumps(res, indent=2))
    print(f"\nA5 laptop CPU: {res['fps_end_to_end']:.1f} FPS end-to-end (decode + detect + track + count, batch 1) "
          f"on {res['cpu_model']}, {res['logical_cpus']} logical CPUs, torch threads {torch_threads}")
    print("Enter fps / CPU model / threads under a5: in the notebook's config cell.")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    main()
