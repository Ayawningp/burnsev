"""Phase 5 test gates: run configuration (offline, no rasters)."""
from datetime import date
from pathlib import Path

import pytest

from burnsev.clean import KEEP
from burnsev.config import FIRES, FireConfig, load_config
from burnsev.severity import EFFIS_THRESHOLDS

MINIMAL = """\
name = "testfire"
perimeter = "perimeter.geojson"
fire_start = 2025-01-07
fire_end = 2025-01-31
pre_window = [2024-12-01, 2025-01-06]
post_window = [2025-02-01, 2025-02-28]
"""


def write(tmp_path, text, name="fire.toml"):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def swap(text, key, new_line):
    """Replace the line starting with ``key =`` by ``new_line`` ('' deletes it)."""
    lines = [new_line if ln.startswith(f"{key} =") else ln for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln) + "\n"


# ============================================================ registry

def test_palisades_registry_matches_phase_1_choices():
    cfg = FIRES["palisades"]
    assert cfg.fire_start == date(2025, 1, 7) and cfg.fire_end == date(2025, 1, 31)
    assert cfg.pre_window == (date(2024, 12, 1), date(2025, 1, 6))
    assert cfg.post_window == (date(2025, 2, 1), date(2025, 2, 28))
    assert cfg.thresholds == EFFIS_THRESHOLDS


# ============================================================ load_config

def test_minimal_file_loads_with_defaults(tmp_path):
    cfg = load_config(write(tmp_path, MINIMAL))
    assert isinstance(cfg, FireConfig)
    assert cfg.name == "testfire"
    assert cfg.fire_start == date(2025, 1, 7) and cfg.fire_end == date(2025, 1, 31)
    assert cfg.pre_window == (date(2024, 12, 1), date(2025, 1, 6))
    assert cfg.post_window == (date(2025, 2, 1), date(2025, 2, 28))
    assert isinstance(cfg.pre_window, tuple) and isinstance(cfg.post_window, tuple)
    default = FireConfig("x", Path("p"), date(2025, 1, 2), date(2025, 1, 2),
                         (date(2025, 1, 1),) * 2, (date(2025, 1, 3),) * 2)
    assert cfg.items is None
    assert cfg.thresholds == default.thresholds == EFFIS_THRESHOLDS
    assert cfg.keep == default.keep == KEEP
    assert (cfg.crs, cfg.resolution, cfg.max_cloud) == (default.crs, default.resolution, default.max_cloud)


def test_relative_paths_are_relative_to_the_toml_file(tmp_path, monkeypatch):
    sub = tmp_path / "configs"
    sub.mkdir()
    text = MINIMAL + 'items = "saved.json"\nout_dir = "../runs"\n'
    p = write(sub, text)
    monkeypatch.chdir(tmp_path)  # a different cwd must not matter
    cfg = load_config(p)
    assert cfg.perimeter.resolve() == (sub / "perimeter.geojson").resolve()
    assert cfg.items.resolve() == (sub / "saved.json").resolve()
    assert cfg.out_dir.resolve() == (tmp_path / "runs").resolve()


def test_absolute_paths_are_kept(tmp_path):
    absolute = (tmp_path / "elsewhere" / "perim.gpkg").resolve()
    text = swap(MINIMAL, "perimeter", f"perimeter = '{absolute}'")  # literal string: no escapes
    cfg = load_config(write(tmp_path, text))
    assert cfg.perimeter == absolute


def test_optional_values_converted(tmp_path):
    text = MINIMAL + (
        "thresholds = [0.1, 0.3]\nkeep = [4, 5, 7]\nresolution = 10\n"
        'max_cloud = 35\ncrs = "EPSG:32610"\n'
    )
    cfg = load_config(write(tmp_path, text))
    assert cfg.thresholds == (0.1, 0.3) and isinstance(cfg.thresholds, tuple)
    assert cfg.keep == (4, 5, 7) and isinstance(cfg.keep, tuple)
    assert cfg.resolution == 10.0 and isinstance(cfg.resolution, float)
    assert cfg.max_cloud == 35.0 and isinstance(cfg.max_cloud, float)
    assert cfg.crs == "EPSG:32610"


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.toml"):
        load_config(tmp_path / "nope.toml")


def test_unknown_key_is_named(tmp_path):
    with pytest.raises(ValueError, match="thresholdz"):
        load_config(write(tmp_path, MINIMAL + "thresholdz = [0.2]\n"))


@pytest.mark.parametrize("key", ["name", "perimeter", "fire_start", "fire_end", "pre_window", "post_window"])
def test_missing_required_key_is_named(tmp_path, key):
    with pytest.raises(ValueError, match=key):
        load_config(write(tmp_path, swap(MINIMAL, key, "")))


def test_quoted_date_refused(tmp_path):
    with pytest.raises(ValueError):
        load_config(write(tmp_path, swap(MINIMAL, "fire_start", 'fire_start = "2025-01-07"')))


def test_datetime_refused(tmp_path):
    with pytest.raises(ValueError):
        load_config(write(tmp_path, swap(MINIMAL, "fire_end", "fire_end = 2025-01-31T12:00:00")))


def test_quoted_window_date_refused(tmp_path):
    text = swap(MINIMAL, "post_window", 'post_window = [2025-02-01, "2025-02-28"]')
    with pytest.raises(ValueError):
        load_config(write(tmp_path, text))


@pytest.mark.parametrize(
    "key, line",
    [
        ("fire_end", "fire_end = 2025-01-01"),                         # ends before it starts
        ("pre_window", "pre_window = [2024-12-01, 2025-01-07]"),       # touches ignition
        ("post_window", "post_window = [2025-01-31, 2025-02-28]"),     # touches containment
        ("pre_window", "pre_window = [2025-01-06, 2024-12-01]"),       # reversed
        ("post_window", "post_window = [2025-02-01]"),                 # one date
        ("post_window", "post_window = [2025-02-01, 2025-02-10, 2025-02-20]"),
    ],
)
def test_inconsistent_dates_refused(tmp_path, key, line):
    with pytest.raises(ValueError):
        load_config(write(tmp_path, swap(MINIMAL, key, line)))
