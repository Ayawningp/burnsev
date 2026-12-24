"""Phase 5 test gates: the whole pipeline, offline.

``phase5_config`` (conftest.py) points ``run`` at Phase 2's synthetic scene
saved to disk: a STAC FeatureCollection whose hrefs are local COGs, and the
synthetic AOI as the perimeter. Same numbers as Phase 4's end-to-end tests:
dNBR = 1.2 (class 4) on every clear pixel, about half masked by the SCL
checkerboard. The network is blocked for every test in this file.
"""
import csv
import dataclasses
import json
import logging
import os
import socket
from datetime import date, datetime, timedelta, timezone

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from shapely.geometry import MultiPolygon, box

from burnsev import stac
from burnsev.crs import CRSMismatchError  # noqa: F401
from burnsev.output import RESAMPLING_NAMES, package_version
from burnsev.pipeline import (
    OUTPUT_NAMES,
    OVERVIEW_RESAMPLING,
    Result,
    gather_items,
    read_perimeter,
    run,
)
from burnsev.severity import CLASS_NAMES, EFFIS_THRESHOLDS, NODATA_CLASS
from burnsev.stac import NoSceneError
from tests.conftest import phase5_inputs

NOW = datetime(2026, 12, 7, 19, 36, tzinfo=timezone.utc)
PRE_IDS = ("SYN_EAST_20241228", "SYN_WEST_20241228")
POST_IDS = ("SYN_EAST_20250206", "SYN_WEST_20250206")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise RuntimeError("network access attempted in an offline test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture
def result(phase5_config):
    return run(phase5_config, now=NOW)


def read(path):
    with rasterio.open(path) as src:
        return src.read(1), src.profile, src.tags()


def snapshot(res):
    """Everything a user could compare between two runs."""
    d, dp, dt = read(res.dnbr_path)
    s, sp, st = read(res.severity_path)
    return {
        "dnbr": d.tobytes(), "severity": s.tobytes(),
        # repr, because nan != nan would make two equal profiles compare unequal
        "profiles": repr((sorted(dp.items()), sorted(sp.items()))), "tags": (dt, st),
        "csv": res.areas_path.read_bytes(), "json": res.provenance_path.read_bytes(),
    }


# ============================================================ decisions

def test_overview_resampling_decided():
    assert OVERVIEW_RESAMPLING["severity"] in ("nearest", "mode"), "classes are labels"
    assert OVERVIEW_RESAMPLING["dnbr"] in RESAMPLING_NAMES
    assert OVERVIEW_RESAMPLING["dnbr"] not in ("nearest", "mode"), "dNBR is a measurement"


# ============================================================ read_perimeter

def test_perimeter_both_crs(phase5_inputs):
    aoi, perim = read_perimeter(phase5_inputs["perimeter"], "EPSG:32611")
    assert isinstance(aoi, gpd.GeoSeries) and isinstance(perim, gpd.GeoSeries)
    assert aoi.crs.to_epsg() == 4326 and perim.crs.to_epsg() == 32611
    expected = phase5_inputs["aoi_utm"].iloc[0]
    assert perim.union_all().symmetric_difference(expected).area < 1.0  # m^2


def test_perimeter_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="nowhere.geojson"):
        read_perimeter(tmp_path / "nowhere.geojson", "EPSG:32611")


def test_perimeter_without_crs(tmp_path, phase5_inputs):
    p = tmp_path / "no_prj.shp"  # a shapefile without its .prj
    gpd.GeoSeries(list(phase5_inputs["aoi_utm"].geometry)).to_file(p)
    assert not p.with_suffix(".prj").exists()
    with pytest.raises(ValueError, match="(?i)crs"):
        read_perimeter(p, "EPSG:32611")


def test_perimeter_mislabelled_as_lonlat(tmp_path, phase5_inputs):
    p = tmp_path / "lies.geojson"  # UTM metres claiming to be EPSG:4326
    phase5_inputs["aoi_utm"].set_crs(4326, allow_override=True).to_file(p, driver="GeoJSON")
    with pytest.raises(ValueError, match="(?i)crs"):
        read_perimeter(p, "EPSG:32611")


# The real Palisades file stores two unburned islands as extra polygons on top
# of the main one ("nested shells") instead of as holes, so 122 ha of unburned
# land counted as fire. Same shape here: a 10 km square with a 2 km island.
# Fire = 100 - 4 = 96 km2.
OUTER = box(350000, 3765000, 360000, 3775000)
ISLAND = box(354000, 3769000, 356000, 3771000)


def write_perimeter(path, geometry):
    gpd.GeoSeries([geometry], crs=32611).to_crs(4326).to_file(path, driver="GeoJSON")
    return path


def test_perimeter_nested_polygon_becomes_a_hole(tmp_path, caplog):
    path = write_perimeter(tmp_path / "nested.geojson", MultiPolygon([OUTER, ISLAND]))
    assert not gpd.read_file(path).is_valid.all()  # the file really is broken
    with caplog.at_level(logging.WARNING, logger="burnsev"):
        aoi, perim = read_perimeter(path, "EPSG:32611")
    assert perim.area.sum() / 1e6 == pytest.approx(96.0, abs=0.01)
    assert not perim.union_all().contains(ISLAND.centroid)
    assert aoi.is_valid.all() and perim.is_valid.all()  # both outputs, not just one
    assert "nested.geojson" in caplog.text  # a repair is never silent


def test_perimeter_valid_file_is_left_alone(tmp_path, caplog):
    path = write_perimeter(tmp_path / "hole.geojson", OUTER.difference(ISLAND))  # a real hole
    with caplog.at_level(logging.WARNING, logger="burnsev"):
        _, perim = read_perimeter(path, "EPSG:32611")
    assert perim.area.sum() / 1e6 == pytest.approx(96.0, abs=0.01)
    assert caplog.text == ""  # nothing repaired, so no warning


# ============================================================ gather_items

def test_gather_items_from_saved_search(phase5_config):
    items = gather_items(phase5_config, None)
    assert sorted(it["id"] for it in items) == sorted(PRE_IDS + POST_IDS)


def test_gather_items_live_searches_each_window(phase5_config, phase5_inputs, monkeypatch):
    calls = []

    def spy(aoi, start, end, *, max_cloud=20.0, **kw):
        calls.append((start, end, max_cloud))
        return [{"id": f"{start}"}]

    monkeypatch.setattr(stac, "search_items", spy)
    cfg = dataclasses.replace(phase5_config, items=None, max_cloud=33.0)
    aoi, _ = read_perimeter(phase5_inputs["perimeter"], cfg.crs)
    got = gather_items(cfg, aoi)
    assert calls == [(*cfg.pre_window, 33.0), (*cfg.post_window, 33.0)]
    assert [g["id"] for g in got] == [str(cfg.pre_window[0]), str(cfg.post_window[0])]


# ============================================================ run: outputs

def test_run_returns_result(result, phase5_config):
    assert isinstance(result, Result)
    out = phase5_config.out_dir / phase5_config.name
    assert result.out_dir == out
    assert result.dnbr_path == out / OUTPUT_NAMES["dnbr"]
    assert result.severity_path == out / OUTPUT_NAMES["severity"]
    assert result.areas_path == out / OUTPUT_NAMES["areas"]
    assert result.provenance_path == out / OUTPUT_NAMES["provenance"]
    assert sorted(os.listdir(out)) == sorted(OUTPUT_NAMES.values())
    assert result.pre_ids == PRE_IDS and result.post_ids == POST_IDS


def test_run_dnbr_cog(result):
    d, prof, tags = read(result.dnbr_path)
    assert prof["dtype"] == "float32" and np.isnan(prof["nodata"])
    assert prof["crs"].to_epsg() == 32611
    assert (prof["transform"].a, -prof["transform"].e) == (20.0, 20.0)
    clear = ~np.isnan(d)
    np.testing.assert_allclose(d[clear], 1.2, atol=1e-5)
    assert 0.4 < clear.mean() < 0.6  # SCL checkerboard
    assert result.valid_fraction == pytest.approx(clear.mean())


def test_run_severity_cog(result):
    s, prof, tags = read(result.severity_path)
    d, dprof, _ = read(result.dnbr_path)
    assert prof["dtype"] == "uint8" and prof["nodata"] == NODATA_CLASS
    assert (prof["transform"], prof["crs"], s.shape) == (dprof["transform"], dprof["crs"], d.shape)
    assert (s[~np.isnan(d)] == 4).all()
    assert (s[np.isnan(d)] == NODATA_CLASS).all()


def test_run_cog_tags_carry_provenance(result):
    for path in (result.dnbr_path, result.severity_path):
        _, _, tags = read(path)
        assert tags["pre_items"] == ",".join(PRE_IDS)
        assert tags["post_items"] == ",".join(POST_IDS)
        assert tags["fire"] == "synthetic"
        assert tags["burnsev_version"] == package_version()
        assert tags["thresholds"] == ",".join(str(t) for t in EFFIS_THRESHOLDS)
    _, _, tags = read(result.severity_path)
    assert all(name in tags["class_names"] for name in CLASS_NAMES)


def test_run_csv_matches_report(result):
    with open(result.areas_path, newline="", encoding="utf-8") as f:
        rows = {r["class"]: r for r in csv.DictReader(f)}
    r = result.report
    assert rows["4"]["hectares"] == f"{r.hectares[4]:.4f}"
    assert rows["255"]["hectares"] == f"{r.masked_ha:.4f}"
    assert all(float(rows[str(k)]["hectares"]) == 0.0 for k in range(4))
    assert 0.4 < r.masked_fraction < 0.6


def test_run_perimeter_area_matches_vector(result, phase5_inputs):
    geom = phase5_inputs["aoi_utm"].iloc[0]
    tolerance_ha = (geom.length / 20) * 400 / 1e4  # one pixel row along the edge
    assert abs(result.report.perimeter_ha - geom.area / 1e4) <= tolerance_ha


def test_run_provenance(result, phase5_config):
    p = json.loads(result.provenance_path.read_text(encoding="utf-8"))
    assert p["created"] == NOW.isoformat()
    assert p["scenes"]["pre"] == list(PRE_IDS) and p["scenes"]["post"] == list(POST_IDS)
    assert p["fire"]["name"] == "synthetic"
    assert p["parameters"]["thresholds"] == list(EFFIS_THRESHOLDS)
    assert p["results"]["masked_fraction"] == pytest.approx(result.report.masked_fraction)
    assert p["results"]["valid_fraction"] == pytest.approx(result.valid_fraction)


def test_run_without_now_uses_current_utc_time(phase5_config):
    res = run(phase5_config)
    created = datetime.fromisoformat(json.loads(res.provenance_path.read_text(encoding="utf-8"))["created"])
    assert created.tzinfo is not None
    assert abs(datetime.now(timezone.utc) - created) < timedelta(minutes=5)


def test_run_logs_what_happened(phase5_config, caplog):
    caplog.set_level(logging.INFO, logger="burnsev")
    run(phase5_config, now=NOW)
    for item_id in PRE_IDS + POST_IDS:
        assert item_id in caplog.text
    assert any(r.name.startswith("burnsev") for r in caplog.records)


# ============================================================ run: reproducibility

def test_two_runs_same_folder_identical(phase5_config):
    first = snapshot(run(phase5_config, now=NOW))
    res = run(phase5_config, now=NOW)  # same folder: replaces the outputs
    assert snapshot(res) == first
    assert sorted(os.listdir(res.out_dir)) == sorted(OUTPUT_NAMES.values())  # no temp files


def test_runs_at_different_times_differ_only_in_created(phase5_config):
    a = snapshot(run(phase5_config, now=NOW))
    b = snapshot(run(phase5_config, now=NOW + timedelta(days=1)))
    for key in ("dnbr", "severity", "profiles", "tags", "csv"):
        assert a[key] == b[key], key
    ja, jb = json.loads(a["json"]), json.loads(b["json"])
    assert ja.pop("created") != jb.pop("created")
    assert ja == jb


# ============================================================ run: bad input

def test_run_bad_perimeter_fails_before_any_item_is_read(phase5_config, tmp_path, monkeypatch):
    def no_items(*a, **k):
        raise AssertionError("items were read before the perimeter was checked")

    monkeypatch.setattr(stac, "load_items", no_items)
    monkeypatch.setattr(stac, "search_items", no_items)
    cfg = dataclasses.replace(phase5_config, perimeter=tmp_path / "missing.geojson")
    with pytest.raises(FileNotFoundError):
        run(cfg, now=NOW)


def test_run_no_post_fire_scene(phase5_config, tmp_path):
    feats = json.loads(phase5_config.items.read_text(encoding="utf-8"))["features"]
    pre_only = tmp_path / "pre_only.json"
    pre_only.write_text(json.dumps({"type": "FeatureCollection",
                                    "features": [f for f in feats if f["id"] in PRE_IDS]}),
                        encoding="utf-8")
    with pytest.raises(NoSceneError, match="post-fire"):
        run(dataclasses.replace(phase5_config, items=pre_only), now=NOW)
    assert not (phase5_config.out_dir / phase5_config.name).exists()  # nothing half-written


def test_run_bad_thresholds_fail(phase5_config):
    with pytest.raises(ValueError):
        run(dataclasses.replace(phase5_config, thresholds=(0.5, 0.1)), now=NOW)


def test_run_perimeter_outside_the_scenes(phase5_config, tmp_path):
    far = tmp_path / "far.geojson"  # a box in Nevada: no synthetic tile covers it
    gpd.GeoSeries([box(-117.0, 38.0, -116.9, 38.1)], crs=4326).to_file(far, driver="GeoJSON")
    with pytest.raises(NoSceneError):
        run(dataclasses.replace(phase5_config, perimeter=far), now=NOW)
