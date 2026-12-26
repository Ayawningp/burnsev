"""Phase 9 test gates, part 2: the batch runner and ``burnsev batch`` (offline).

``batch_configs`` (conftest.py) gives two good fires (alpha, beta) and two
broken ones: ``no_perimeter`` loads but can't run, ``typo`` doesn't load.
"""
import dataclasses
import json
import logging
import os
import socket
from datetime import date, datetime, timezone
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
from pyproj import CRS
from shapely.geometry import box

from burnsev import pipeline
from burnsev.batch import BatchReport, FireFailure, FireRun, run_batch, utm_mismatch
from burnsev.cli import EXIT_SOME_FAILED, expand_patterns, main
from burnsev.config import FIRES, load_config
from burnsev.export import TABLES_PROVENANCE
from burnsev.schema import BATCH_TABLES

ROOT = Path(__file__).resolve().parents[1]
NOW = datetime(2026, 12, 23, 20, 0, tzinfo=timezone.utc)
TABLE_FILES = sorted([*(f"{name}.parquet" for name in BATCH_TABLES), TABLES_PROVENANCE])


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise RuntimeError("network access attempted in an offline test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def exit_code(argv):
    try:
        return main([str(a) for a in argv])
    except SystemExit as e:
        return e.code


def names(report):
    return [r.config.name for r in report.runs]


# ============================================================ the configs in the repo

def test_config_labels_are_optional(batch_configs):
    alpha, beta = load_config(batch_configs["alpha"]), load_config(batch_configs["beta"])
    assert (alpha.display_name, alpha.biome) == ("Alpha", "chaparral")
    assert (beta.display_name, beta.biome) == ("", "unspecified")


def test_repo_fire_configs():
    paths = sorted((ROOT / "configs" / "fires").glob("*.toml"))
    configs = [load_config(p) for p in paths] + [load_config(ROOT / "configs" / "palisades.toml")]
    assert len(configs) >= 4, "Palisades, Eaton and at least two wildland fires"
    ids = [c.name for c in configs]
    assert len(set(ids)) == len(ids)
    for path, cfg in zip(paths, configs):
        text = path.read_text(encoding="utf-8")
        assert "\ncrs =" in text, f"{path.name}: state the CRS, the default is only right in zone 11"
        assert CRS.from_user_input(cfg.crs).is_projected
        assert cfg.name == path.stem and cfg.display_name and cfg.biome != "unspecified"
        assert cfg.perimeter.resolve().parent == ROOT / "data"
        assert cfg.out_dir.resolve() == ROOT / "outputs"


# ============================================================ utm_mismatch

def fire_at(tmp_path, lon, lat, crs, *, file_crs=4326):
    path = tmp_path / "somewhere.geojson"
    fire = gpd.GeoSeries([box(lon - 0.05, lat - 0.05, lon + 0.05, lat + 0.05)], crs=4326)
    fire.to_crs(file_crs).to_file(path, driver="GeoJSON")
    return dataclasses.replace(FIRES["palisades"], perimeter=path, crs=crs)


@pytest.mark.parametrize("lon, lat, crs, expected", [
    (-118.6, 34.1, "EPSG:32611", None),   # Palisades
    (-121.7, 39.9, "EPSG:32611", 32610),  # Park with the default CRS: the trap
    (-121.7, 39.9, "EPSG:32610", None),
    (-121.7, 39.9, "epsg:32610", None),   # compare CRSs, not text
    (-121.7, 39.9, "EPSG:5070", 32610),
])
def test_utm_mismatch(tmp_path, lon, lat, crs, expected):
    assert utm_mismatch(fire_at(tmp_path, lon, lat, crs)) == expected


def test_utm_mismatch_perimeter_file_in_another_crs(tmp_path):
    assert utm_mismatch(fire_at(tmp_path, -121.7, 39.9, "EPSG:32611", file_crs=3310)) == 32610


def test_utm_mismatch_missing_perimeter(tmp_path):
    cfg = dataclasses.replace(FIRES["palisades"], perimeter=tmp_path / "gone.geojson")
    with pytest.raises(FileNotFoundError):
        utm_mismatch(cfg)


# ============================================================ run_batch

def test_batch_runs_every_fire_in_order(batch_configs, tmp_path):
    report = run_batch([batch_configs["beta"], batch_configs["alpha"]], now=NOW)
    assert isinstance(report, BatchReport) and report.failures == []
    assert names(report) == ["beta_2025", "alpha_2025"]
    for run in report.runs:
        assert isinstance(run, FireRun) and run.seconds > 0
        assert run.result.out_dir.resolve() == (tmp_path / "out" / run.config.name).resolve()
        created = json.loads(run.result.provenance_path.read_text(encoding="utf-8"))["created"]
        assert created == NOW.isoformat()


def test_batch_continues_after_failures(batch_configs, caplog):
    order = ["typo", "alpha", "no_perimeter", "beta"]
    report = run_batch([batch_configs[k] for k in order], now=NOW)
    assert names(report) == ["alpha_2025", "beta_2025"]
    assert all(isinstance(f, FireFailure) for f in report.failures)
    assert [Path(f.config_path).name for f in report.failures] == ["typo.toml", "no_perimeter.toml"]
    assert report.failures[0].error.startswith("ValueError: ")
    assert "thresholdz" in report.failures[0].error
    assert report.failures[1].error.startswith("FileNotFoundError: ")
    assert "gone.geojson" in report.failures[1].error


def test_failures_keep_the_input_order(batch_configs):
    """The config that fails to RUN comes first here, the one that fails to LOAD second."""
    report = run_batch([batch_configs["no_perimeter"], batch_configs["typo"]], now=NOW)
    assert report.runs == []
    assert [Path(f.config_path).name for f in report.failures] == ["no_perimeter.toml", "typo.toml"]


def test_a_bug_in_one_fire_is_contained_but_visible(batch_configs, monkeypatch, caplog):
    real_run = pipeline.run

    def buggy(config, **kwargs):
        if config.name == "alpha_2025":
            raise KeyError("a bug in the pipeline")
        return real_run(config, **kwargs)

    monkeypatch.setattr(pipeline, "run", buggy)
    with caplog.at_level(logging.INFO, logger="burnsev"):
        report = run_batch([batch_configs["alpha"], batch_configs["beta"]], now=NOW)
    assert names(report) == ["beta_2025"]
    assert "KeyError" in report.failures[0].error
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert errors and errors[0].exc_info, "log the traceback, or the bug is invisible"


def test_ctrl_c_stops_the_batch(batch_configs, monkeypatch):
    def interrupted(config, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(pipeline, "run", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run_batch([batch_configs["alpha"], batch_configs["beta"]], now=NOW)


def test_duplicate_names_fail_before_any_run(batch_configs, tmp_path, monkeypatch):
    twin = tmp_path / "twin.toml"
    twin.write_text(batch_configs["alpha"].read_text(encoding="utf-8"), encoding="utf-8")

    def no_run(*args, **kwargs):
        raise AssertionError("a fire ran before the names were checked")

    monkeypatch.setattr(pipeline, "run", no_run)
    with pytest.raises(ValueError, match="alpha_2025"):
        run_batch([batch_configs["alpha"], batch_configs["beta"], twin], now=NOW)


def test_empty_batch():
    with pytest.raises(ValueError):
        run_batch([])


def test_batch_warns_about_the_wrong_zone_and_still_runs(batch_configs, caplog):
    path = batch_configs["beta"]
    path.write_text(path.read_text(encoding="utf-8") + 'crs = "EPSG:32610"\n', encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="burnsev"):
        report = run_batch([batch_configs["alpha"], path], now=NOW)
    assert len(report.runs) == 2
    warnings = [r.getMessage() for r in caplog.records
                if r.levelno == logging.WARNING and r.name == "burnsev.batch"]
    assert len(warnings) == 1
    assert "beta_2025" in warnings[0] and "32611" in warnings[0]


def test_batch_logs_timing_per_fire(batch_configs, caplog):
    with caplog.at_level(logging.INFO, logger="burnsev.batch"):
        run_batch([batch_configs["alpha"], batch_configs["beta"]], now=NOW)
    messages = [r.getMessage() for r in caplog.records if r.name == "burnsev.batch"]
    for name in ("alpha_2025", "beta_2025"):
        assert any(name in m for m in messages)


# ============================================================ burnsev batch

def test_expand_patterns(batch_configs, tmp_path):
    got = expand_patterns([str(tmp_path / "*_2025.toml"), "plain.toml"])
    assert [p.name for p in got] == ["alpha_2025.toml", "beta_2025.toml", "plain.toml"]
    with pytest.raises(ValueError, match="nothing"):
        expand_patterns([str(tmp_path / "nothing*.toml")])


def test_cli_batch(batch_configs, tmp_path, capsys):
    out = tmp_path / "tables"
    assert exit_code(["batch", tmp_path / "*_2025.toml", "--out", out]) == 0
    assert sorted(os.listdir(out)) == TABLE_FILES
    printed = capsys.readouterr().out.splitlines()
    assert sorted(Path(line).name for line in printed) == TABLE_FILES
    assert set(pd.read_parquet(out / "dim_fire.parquet")["fire_id"]) == {"alpha_2025", "beta_2025"}
    assert json.loads((out / TABLES_PROVENANCE).read_text(encoding="utf-8"))["failures"] == []


def test_cli_batch_one_broken_config(batch_configs, tmp_path, capsys):
    out = tmp_path / "tables"
    argv = ["batch", batch_configs["alpha"], batch_configs["typo"], batch_configs["beta"], "--out", out]
    assert exit_code(argv) == EXIT_SOME_FAILED
    assert sorted(os.listdir(out)) == TABLE_FILES
    assert len(pd.read_parquet(out / "dim_fire.parquet")) == 2
    captured = capsys.readouterr()
    assert "typo.toml" in captured.err and "thresholdz" in captured.err
    assert "typo.toml" not in captured.out
    failures = json.loads((out / TABLES_PROVENANCE).read_text(encoding="utf-8"))["failures"]
    assert [f["config"] for f in failures] == ["typo.toml"]


def test_cli_batch_all_failed_keeps_old_tables(batch_configs, tmp_path):
    out = tmp_path / "tables"
    assert exit_code(["batch", batch_configs["alpha"], "--out", out]) == 0
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    assert exit_code(["batch", batch_configs["typo"], "--out", out]) == EXIT_SOME_FAILED
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


@pytest.mark.parametrize("argv", [["batch"], ["batch", "no_such_*.toml"]])
def test_cli_batch_user_errors(argv, capsys):
    assert exit_code(argv) == 2
    err = capsys.readouterr().err
    assert "burnsev batch: error:" in err and "Traceback" not in err


def test_cli_batch_duplicate_names(batch_configs, tmp_path, capsys):
    argv = ["batch", batch_configs["alpha"], batch_configs["alpha"], "--out", tmp_path / "t"]
    assert exit_code(argv) == 2
    assert "alpha_2025" in capsys.readouterr().err


def test_cli_batch_export_bugs_are_not_disguised(batch_configs, tmp_path, monkeypatch):
    def buggy(*args, **kwargs):
        raise ValueError("a bug in the exporter")

    monkeypatch.setattr("burnsev.cli.build_tables", buggy)
    with pytest.raises(ValueError, match="exporter"):
        main(["batch", str(batch_configs["alpha"]), "--out", str(tmp_path / "t")])
