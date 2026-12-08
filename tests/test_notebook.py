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
    assert re.search(r"^RESTORE_FROM = None", src, re.M)
    assert 'mask_ignore_in_train=False' in src
    assert 'yolo_weights="yolov8s.pt"' in src
    assert "np.asfarray" not in src and "iou_matrix(" not in src      # NumPy-2 pitfalls
    assert ".itertuples(" not in src                                   # renames the "class" column
