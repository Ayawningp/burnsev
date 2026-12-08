"""Phase 5 test gates: the ``burnsev`` command (offline).

Most tests call ``main(argv)`` directly; one runs ``python -m burnsev`` in a
subprocess to prove the real entry point works end to end.
"""
import os
import socket
import subprocess
import sys
from importlib.metadata import entry_points
from pathlib import Path

import pytest

from burnsev import pipeline
from burnsev.cli import build_parser, config_from_args, main
from burnsev.config import FIRES
from burnsev.output import package_version
from burnsev.pipeline import OUTPUT_NAMES

PRE_IDS = ("SYN_EAST_20241228", "SYN_WEST_20241228")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise RuntimeError("network access attempted in an offline test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def exit_code(argv):
    """main's return value, or the code it exited with (argparse exits)."""
    try:
        return main(argv)
    except SystemExit as e:
        return e.code


@pytest.fixture
def toml_config(tmp_path, phase5_inputs):
    """A TOML config next to the synthetic inputs, using relative paths."""
    p = tmp_path / "synthetic.toml"
    p.write_text(
        'name = "synthetic"\n'
        f'perimeter = "{phase5_inputs["perimeter"].name}"\n'
        f'items = "{phase5_inputs["items"].name}"\n'
        'out_dir = "out"\n'
        "fire_start = 2025-01-07\nfire_end = 2025-01-31\n"
        "pre_window = [2024-12-01, 2025-01-06]\npost_window = [2025-02-01, 2025-02-28]\n",
        encoding="utf-8",
    )
    return p


# ============================================================ packaging

def test_console_script_registered():
    eps = [e.value for e in entry_points(group="console_scripts") if e.name == "burnsev"]
    assert eps, 'add [project.scripts] burnsev = "burnsev.cli:main", then pip install -e .'
    assert eps == ["burnsev.cli:main"]


def test_help_exits_zero(capsys):
    assert exit_code(["--help"]) == 0
    out = capsys.readouterr().out
    assert "--fire" in out and "--config" in out


def test_version(capsys):
    assert exit_code(["--version"]) == 0
    assert package_version() in capsys.readouterr().out


# ============================================================ parsing

def test_parser_overrides_are_paths():
    args = build_parser().parse_args(["--fire", "palisades", "--out", "x", "--items", "i.json"])
    assert args.fire == "palisades"
    assert isinstance(args.out, Path) and isinstance(args.items, Path)


def test_config_from_args_applies_only_given_overrides(tmp_path):
    args = build_parser().parse_args(["--fire", "palisades", "--out", str(tmp_path)])
    cfg = config_from_args(args)
    assert cfg.out_dir == tmp_path
    base = FIRES["palisades"]
    assert (cfg.perimeter, cfg.items, cfg.fire_start, cfg.thresholds) == (
        base.perimeter, base.items, base.fire_start, base.thresholds)
    assert FIRES["palisades"].out_dir == base.out_dir  # registry not mutated


def test_config_from_args_reads_toml(toml_config, tmp_path):
    cfg = config_from_args(build_parser().parse_args(["--config", str(toml_config)]))
    assert cfg.name == "synthetic"
    assert cfg.out_dir.resolve() == (tmp_path / "out").resolve()


@pytest.mark.parametrize("argv", [[], ["--fire", "palisades", "--config", "x.toml"]])
def test_exactly_one_of_fire_or_config(argv, capsys):
    assert exit_code(argv) == 2
    assert "burnsev: error:" in capsys.readouterr().err


# ============================================================ running

def test_run_from_config(toml_config, tmp_path, capsys):
    assert exit_code(["--config", str(toml_config)]) == 0
    out_dir = tmp_path / "out" / "synthetic"
    assert sorted(os.listdir(out_dir)) == sorted(OUTPUT_NAMES.values())
    printed = capsys.readouterr().out.splitlines()
    assert {Path(line).name for line in printed} == set(OUTPUT_NAMES.values())


def test_run_registry_fire_with_overrides(phase5_inputs, tmp_path):
    # Palisades' dates and windows happen to fit the synthetic scene.
    argv = ["--fire", "palisades", "--perimeter", str(phase5_inputs["perimeter"]),
            "--items", str(phase5_inputs["items"]), "--out", str(tmp_path / "runs")]
    assert exit_code(argv) == 0
    assert (tmp_path / "runs" / "palisades" / OUTPUT_NAMES["severity"]).exists()


def test_verbose_logs_to_stderr_not_stdout(toml_config, capsys):
    assert exit_code(["--config", str(toml_config), "-v"]) == 0
    captured = capsys.readouterr()
    assert PRE_IDS[0] not in captured.out  # stdout: paths only


# ============================================================ user errors -> exit 2

def test_unknown_fire(capsys):
    assert exit_code(["--fire", "nosuch"]) == 2
    err = capsys.readouterr().err
    assert "burnsev: error:" in err and "palisades" in err


def test_missing_config_file(tmp_path, capsys):
    assert exit_code(["--config", str(tmp_path / "gone.toml")]) == 2
    err = capsys.readouterr().err
    assert "gone.toml" in err and "Traceback" not in err


def test_perimeter_in_wrong_crs(toml_config, phase5_inputs, tmp_path, capsys):
    bad = tmp_path / "lies.geojson"  # UTM metres labelled EPSG:4326
    phase5_inputs["aoi_utm"].set_crs(4326, allow_override=True).to_file(bad, driver="GeoJSON")
    assert exit_code(["--config", str(toml_config), "--perimeter", str(bad)]) == 2
    err = capsys.readouterr().err
    assert "burnsev: error:" in err and "crs" in err.lower()


def test_no_usable_scenes(toml_config, tmp_path, capsys):
    import json

    items = json.loads((tmp_path / "items.json").read_text(encoding="utf-8"))
    items["features"] = [f for f in items["features"] if f["id"] in PRE_IDS]
    pre_only = tmp_path / "pre_only.json"
    pre_only.write_text(json.dumps(items), encoding="utf-8")
    assert exit_code(["--config", str(toml_config), "--items", str(pre_only)]) == 2
    assert "post-fire" in capsys.readouterr().err


def test_bugs_are_not_disguised_as_user_errors(toml_config, monkeypatch):
    def buggy(*a, **k):
        raise KeyError("a bug in the pipeline")

    monkeypatch.setattr(pipeline, "run", buggy)
    with pytest.raises(KeyError):
        main(["--config", str(toml_config)])


# ============================================================ real process

def test_python_dash_m_end_to_end(toml_config, tmp_path):
    proc = subprocess.run(
        [sys.executable, "-m", "burnsev", "--config", str(toml_config)],
        capture_output=True, text=True, timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    assert (tmp_path / "out" / "synthetic" / OUTPUT_NAMES["provenance"]).exists()


def test_python_dash_m_bad_argument_exits_nonzero(tmp_path):
    proc = subprocess.run(
        [sys.executable, "-m", "burnsev", "--config", str(tmp_path / "gone.toml")],
        capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 2
    assert "burnsev: error:" in proc.stderr and "Traceback" not in proc.stderr
