"""Phase 6 test gates: the demo notebook.

Two kinds of gate:
* Static: read notebooks/demo.ipynb as JSON and parse each code cell. No
  kernel needed, so these are fast.
* Executed: run the whole notebook in a fresh kernel with papermill, on the
  synthetic fixture (offline). That is "Restart & Run All", automated.

papermill swaps in parameters by finding the cell tagged ``parameters``:
the industry-standard way to run one notebook on many inputs.
"""
import ast
import dataclasses
import re
from pathlib import Path

import nbformat
import numpy as np
import papermill
import pytest
import rasterio
from rasterio.transform import from_bounds

from burnsev.config import FIRES, load_config
from burnsev.pipeline import OUTPUT_NAMES

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "demo.ipynb"
PARAMETERS = ("CONFIG", "OUT_DIR", "OFFICIAL")
SECTIONS = (  # the story a reader needs, in order (roadmap, Phase 6)
    "where and when",
    "scenes",
    "true colour",
    "dnbr",
    "severity map",
    "area",
    "official",
    "caveats",
)
MIN_FIGURES = 4  # true colour, dNBR histogram, severity map, official comparison


@pytest.fixture(scope="module")
def nb():
    nb = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(nb)
    return nb


def code_cells(nb):
    return [c for c in nb.cells if c.cell_type == "code"]


def parse(cell):
    """AST of a code cell, with IPython magics/shell lines blanked out."""
    lines = ["" if ln.lstrip().startswith(("%", "!")) else ln for ln in cell.source.splitlines()]
    return ast.parse("\n".join(lines))


# ============================================================ static gates

def test_first_code_cell_is_tagged_parameters(nb):
    first = code_cells(nb)[0]
    assert "parameters" in first.metadata.get("tags", []), "tag the first code cell 'parameters'"
    assigned = {t.id for node in parse(first).body if isinstance(node, ast.Assign)
                for t in node.targets if isinstance(t, ast.Name)}
    assert set(PARAMETERS) <= assigned


def test_parameters_cell_holds_only_assignments(nb):
    for node in parse(code_cells(nb)[0]).body:
        assert isinstance(node, (ast.Assign, ast.AnnAssign)), "parameters cell: plain assignments only"


def test_no_definitions_in_the_notebook(nb):
    """Logic belongs in the package, where it is tested."""
    for i, cell in enumerate(code_cells(nb)):
        for node in ast.walk(parse(cell)):
            assert not isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
            ), f"code cell {i}: move `{type(node).__name__}` into src/burnsev/"


def test_imports_the_package_and_nothing_private(nb):
    imported = []
    for cell in code_cells(nb):
        for node in ast.walk(parse(cell)):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("burnsev"):
                imported += [a.name for a in node.names]
            elif isinstance(node, ast.Import):
                imported += [a.name for a in node.names if a.name.startswith("burnsev")]
    assert imported, "the notebook must import burnsev"
    private = [n for n in imported if n.split(".")[-1].startswith("_")]
    assert not private, f"private names are not the package's API: {private}"


def test_story_sections_in_order(nb):
    headings = [
        ln.lstrip("#").strip().lower()
        for c in nb.cells if c.cell_type == "markdown"
        for ln in c.source.splitlines() if re.match(r"^#{2,3}\s", ln)
    ]
    found = []
    for section in SECTIONS:
        idx = [i for i, h in enumerate(headings) if section in h]
        assert idx, f"missing a '## ...{section}...' section"
        found.append(idx[0])
    assert found == sorted(found), "sections out of order"


def test_no_todo_left(nb):
    left = [i for i, c in enumerate(nb.cells) if "TODO" in c.source]
    assert not left, f"cells still marked TODO: {left}"


def test_caveats_are_written(nb):
    md = [c.source for c in nb.cells if c.cell_type == "markdown"]
    i = next(i for i, s in enumerate(md) if "caveats" in s.lower())
    bullets = [ln for s in md[i:] for ln in s.splitlines() if re.match(r"^\s*[-*]\s+\S", ln)]
    assert len(bullets) >= 3, "at least three caveats, as a bulleted list"


def test_committed_notebook_has_no_error_outputs(nb):
    errors = [i for i, c in enumerate(code_cells(nb))
              for o in c.get("outputs", []) if o.output_type == "error"]
    assert not errors, f"re-run before committing: error outputs in code cells {errors}"


def test_palisades_toml_matches_the_registry():
    """configs/palisades.toml and FIRES["palisades"] describe the same run."""
    toml = load_config(ROOT / "configs" / "palisades.toml")
    reg = FIRES["palisades"]
    assert toml.perimeter.resolve() == (ROOT / reg.perimeter).resolve()
    assert toml.out_dir.resolve() == (ROOT / reg.out_dir).resolve()
    same = dataclasses.replace(toml, perimeter=reg.perimeter, out_dir=reg.out_dir)
    assert same == reg


# ============================================================ executed gate

@pytest.fixture
def notebook_inputs(tmp_path, phase5_inputs, synthetic_scene):
    """A TOML for the synthetic fire and a fake 'official' map in EPSG:4326.

    The official map is deliberately in another CRS and at another
    resolution, as a real one would be: the notebook must reproject it.
    """
    toml = tmp_path / "synthetic.toml"
    toml.write_text(
        'name = "synthetic"\n'
        f'perimeter = "{phase5_inputs["perimeter"].name}"\n'
        f'items = "{phase5_inputs["items"].name}"\n'
        "fire_start = 2025-01-07\nfire_end = 2025-01-31\n"
        "pre_window = [2024-12-01, 2025-01-06]\npost_window = [2025-02-01, 2025-02-28]\n",
        encoding="utf-8",
    )
    minx, miny, maxx, maxy = synthetic_scene["aoi_utm"].buffer(200).to_crs(4326).total_bounds  # metres
    data = np.full((40, 60), 4, dtype="uint8")  # "high" everywhere ...
    data[:, :6] = 0                             # ... except a nodata strip
    official = tmp_path / "official.tif"
    with rasterio.open(
        official, "w", driver="GTiff", height=40, width=60, count=1, dtype="uint8",
        crs="EPSG:4326", transform=from_bounds(minx, miny, maxx, maxy, 60, 40), nodata=0,
    ) as dst:
        dst.write(data, 1)
    return {"CONFIG": str(toml), "OUT_DIR": str(tmp_path / "out"), "OFFICIAL": str(official)}


def test_runs_top_to_bottom_offline(tmp_path, notebook_inputs, monkeypatch):
    # The kernel is a separate process, so the socket patch other tests use
    # cannot reach it. A dead proxy makes any HTTP(S) attempt fail fast
    # instead (the kernel's own ZeroMQ link to us is not HTTP, so unaffected).
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        monkeypatch.setenv(var, "http://127.0.0.1:9")

    executed = tmp_path / "executed.ipynb"
    papermill.execute_notebook(
        str(NOTEBOOK), str(executed), parameters=notebook_inputs,
        kernel_name="python3", cwd=str(NOTEBOOK.parent), progress_bar=False,
    )
    run = nbformat.read(executed, as_version=4)

    outputs = [o for c in code_cells(run) for o in c.get("outputs", [])]
    figures = [o for o in outputs if "image/png" in o.get("data", {})]
    assert len(figures) >= MIN_FIGURES, f"expected >= {MIN_FIGURES} figures, got {len(figures)}"
    tables = [o["data"]["text/html"] for o in outputs if "text/html" in o.get("data", {})]
    assert any("not_measured" in t for t in tables), "show the area table, incl. not_measured"

    out_dir = Path(notebook_inputs["OUT_DIR"]) / "synthetic"
    for name in OUTPUT_NAMES.values():
        assert (out_dir / name).exists(), f"the run should have written {name}"
