"""Static checks on the newest notebook version: valid nbformat, every code cell compiles, required structure."""
import ast
import re

import nbformat

from conftest import notebook_path


def test_nbformat_valid():
    nb = nbformat.read(str(notebook_path()), as_version=4)
    nbformat.validate(nb)


def test_every_code_cell_parses(nb):
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]), filename=f"cell {i}")


def test_part_order_and_markdown_before_each_part(nb):
    heads = [("".join(c["source"]).splitlines() or [""])[0] for c in nb["cells"] if c["cell_type"] == "markdown"]
    order = ["## Part 0", "## Core library", "## Part A", "## Part B", "## Part C", "## Part D",
             "## Part E", "## Part F", "## Part G", "## Part H", "## Part I", "## Results summary"]
    pos = [next(i for i, h in enumerate(heads) if h.startswith(o)) for o in order]
    assert pos == sorted(pos), "parts out of order"


def test_kaggle_paths_and_flags(nb):
    src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    for p in ["/kaggle/input/datasets/rifat963/dhakaai-dhaka-based-traffic-detection-dataset",
              "/kaggle/input/datasets/mmrminhaz/ua-detrac",
              "/kaggle/input/datasets/mmrminhaz/vs13-dataset"]:
        assert p in src
    assert re.search(r'^RESTORE_FROM = "/kaggle/input/datasets/mmrminhaz/traffic-restore-pack"', src, re.M)   # v3: fast mode
    assert 'mask_ignore_in_train=False' in src
    assert 'yolo_weights="yolov8s.pt"' in src
    assert "np.asfarray" not in src and "iou_matrix(" not in src      # NumPy-2 pitfalls
    assert ".itertuples(" not in src                                   # renames the "class" column


def test_unattended_run_structure(nb):
    """v2+: PREFLIGHT before any training, guarded Parts C-I, non-interactive, How-to-run box, packaging."""
    cells = [(c["cell_type"], "".join(c["source"]), c.get("metadata", {}).get("tags", [])) for c in nb["cells"]]
    code = "\n".join(s for t, s, _ in cells if t == "code")
    head = cells[0][1]
    assert "How to run" in head and "Save & Run All (Commit)" in head and "restore_pack.zip" in head
    for inp in ["traffic-restore-pack", "ua-detrac", "vs13-dataset", "dhakaai"]:                  # v3: four inputs
        assert inp in head, inp
    assert "FAST MODE" in head and "RESTORE_FROM = None" in head
    assert re.search(r"^PREFLIGHT = not FAST_MODE", code, re.M)                   # v3: on in a full run, off in fast mode
    for bad in ["plt.show(", "input(", "ipywidgets", "interact("]:
        assert bad not in code, bad
    heads = [s.splitlines()[0] for t, s, _ in cells if t == "markdown" and s]
    assert heads.index(next(h for h in heads if h.startswith("## PREFLIGHT"))) < heads.index(next(h for h in heads if h.startswith("## Part A")))
    pre = next(i for i, (_, _, tg) in enumerate(cells) if "preflight" in tg)
    assert all(i > pre for i, (_, s, _) in enumerate(cells) if "m.train(" in s)            # no training before the PREFLIGHT
    for p in "CDEFGHI":
        assert re.search(rf'run_part\("{p}", ', code), f"Part {p} is not guarded"
    assert code.count('part("A", required=True)') == 6 and code.count('part("B", required=True)') == 3
    for out in ['"summary.csv"', '"summary.md"', '"results.json"', '"restore_pack"', '"outputs"), "zip"']:
        assert out in code, out


def test_final_viva_cell_and_no_mojibake(nb):
    """final: VIVA cell right after "How to run"; no mis-decoded UTF-8 anywhere in the source (plot labels included)"""
    cells = [(c["cell_type"], "".join(c["source"]), c.get("metadata", {}).get("tags", [])) for c in nb["cells"]]
    assert cells[1][0] == "markdown" and cells[1][1].startswith("## VIVA")
    kind, src, tags = cells[2]
    assert kind == "code" and "viva_cfg" in tags
    for v in ["VIVA_SEQ", "VIVA_LINE", "VIVA_VS13"]:
        assert re.search(rf"^{v} += None", src, re.M), v
    assert re.search(r"^VIVA_ONLY = False", src, re.M)
    for _, s, _ in cells:
        for bad in ["\u00c2", "\u00c3", "\u00e2\u20ac", "\u00e2\u02c6"]:          # Â, Ã, â€, âˆ
            assert bad not in s, (bad, s[:80])
    code = "\n".join(s for t, s, _ in cells if t == "code")
    for call in re.findall(r"(?:set_xlabel|set_ylabel|set_title|label=|text\()[^\n]*", code):
        assert all(ord(ch) < 128 or ch in "–—·×±−→≥≤°" for ch in call), call
    assert "laptop_cpu_fps: 2.83" in code
