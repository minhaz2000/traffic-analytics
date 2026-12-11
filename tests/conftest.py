"""Shared helpers: load the newest notebook version and execute its library cells without Kaggle data."""
import json
import os
import re
from pathlib import Path

import pytest

os.environ.setdefault("MPLBACKEND", "Agg")
REPO = Path(__file__).resolve().parents[1]


def notebook_path():
    if os.environ.get("NOTEBOOK"):
        return Path(os.environ["NOTEBOOK"])
    final = REPO / "notebooks" / "traffic_analytics_final.ipynb"      # the submitted version wins over v1..vN
    if final.exists():
        return final
    nbs = sorted((REPO / "notebooks").glob("traffic_analytics_v*.ipynb"),
                 key=lambda p: int(re.search(r"_v(\d+)\.ipynb$", p.name).group(1)))
    assert nbs, "no notebooks/traffic_analytics_v*.ipynb"
    return nbs[-1]


def set_restore_from(src, value):
    """Part 0 source with the RESTORE_FROM default replaced (v3 defaults to the Kaggle restore pack = fast mode)."""
    line = f"RESTORE_FROM = {None if value is None else str(value)!r}"
    new, n = re.subn(r"^RESTORE_FROM = .*$", lambda m: line, src, count=1, flags=re.M)
    assert n == 1, "no RESTORE_FROM line in Part 0"
    return new


def cells_with_tag(nb, tag):
    return ["".join(c["source"]) for c in nb["cells"]
            if c["cell_type"] == "code" and tag in c.get("metadata", {}).get("tags", [])]


@pytest.fixture(scope="session")
def nb():
    return json.loads(notebook_path().read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def lib(nb, tmp_path_factory):
    """Namespace with the config, core, camera-config and MOG2 cells executed (no ultralytics, no datasets)."""
    import yaml
    work = tmp_path_factory.mktemp("work")
    for d in ["cache", "configs", "outputs"]:
        (work / d).mkdir()
    ns = {"__name__": "nb_lib", "WORK": work, "yaml": yaml}
    for tag in ["config", "core", "camcfg", "mog2"]:
        src = cells_with_tag(nb, tag)
        assert src, f"no cell tagged {tag!r}"
        for s in src:
            exec(compile(s, f"<{tag}>", "exec"), ns)
    return ns
