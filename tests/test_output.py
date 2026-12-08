"""Phase 5 test gates: writing outputs (offline).

Rasters here are tiny hand-built DataArrays on an odc-geo grid, plus one
1100 x 1100 uint8 raster big enough for GDAL to build overviews.
"""
import csv
import inspect
import json
import math
import os
import socket
from datetime import date, datetime, timezone
from pathlib import Path

import dask.array as da
import numpy as np
import pytest
import rasterio
from affine import Affine
from odc.geo.geobox import GeoBox
from odc.geo.xr import wrap_xr

from burnsev.config import FireConfig
from burnsev.output import (
    CSV_COLUMNS,
    atomic_path,
    build_provenance,
    file_sha256,
    package_version,
    write_area_csv,
    write_cog,
    write_json,
)
from burnsev.severity import CLASS_NAMES, NODATA_CLASS, AreaReport
from burnsev.stac import COLLECTION

ORIGIN = (360000.0, 3770400.0)
UTM = "EPSG:32611"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise RuntimeError("network access attempted in an offline test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def band(arr, res=20, crs=UTM, origin=ORIGIN, chunk=2):
    """Wrap a 2-D numpy array as a lazy DataArray on a north-up grid."""
    g = GeoBox(np.shape(arr), Affine(res, 0, origin[0], 0, -res, origin[1]), crs)
    return wrap_xr(np.asarray(arr), g).chunk(chunk)


def exploding(shape, dtype=np.uint8):
    """A lazy DataArray on a valid grid whose computation raises."""
    ok = band(np.zeros(shape, dtype))

    def boom(block):
        raise RuntimeError("simulated S3 read failure")

    bad = ok.data.map_blocks(boom, dtype=dtype, meta=np.array((), dtype=dtype))
    return ok.copy(data=bad)


def listing(folder):
    return sorted(os.listdir(folder))


CLASSES = np.array([[0, 1, 2, 3, 4], [4, 3, 255, 1, 0], [2, 2, 2, 255, 4]], np.uint8)
DNBR = np.array([[0.05, 0.2, np.nan, 0.5], [0.9, -0.1, 0.3, np.nan]], np.float32)


# ============================================================ 1. atomic_path

def test_atomic_success_replaces_and_cleans_up(tmp_path):
    target = tmp_path / "out.txt"
    target.write_text("old", encoding="utf-8")
    with atomic_path(target) as tmp:
        assert Path(tmp).parent == tmp_path  # same folder: rename is atomic
        assert Path(tmp) != target
        Path(tmp).write_text("new", encoding="utf-8")
        assert target.read_text(encoding="utf-8") == "old"  # not yet
    assert target.read_text(encoding="utf-8") == "new"
    assert listing(tmp_path) == ["out.txt"]


def test_atomic_failure_keeps_old_file(tmp_path):
    target = tmp_path / "out.txt"
    target.write_text("old", encoding="utf-8")
    with pytest.raises(KeyError, match="mid-write"):
        with atomic_path(target) as tmp:
            Path(tmp).write_text("half", encoding="utf-8")
            raise KeyError("mid-write")
    assert target.read_text(encoding="utf-8") == "old"
    assert listing(tmp_path) == ["out.txt"]


def test_atomic_failure_before_writing_anything(tmp_path):
    target = tmp_path / "out.txt"
    with pytest.raises(RuntimeError):
        with atomic_path(target):
            raise RuntimeError("nothing written")
    assert listing(tmp_path) == []


def test_atomic_creates_parent_dirs(tmp_path):
    target = tmp_path / "a" / "b" / "out.txt"
    with atomic_path(target) as tmp:
        Path(tmp).write_text("x", encoding="utf-8")
    assert target.read_text(encoding="utf-8") == "x"


# ============================================================ 2. write_cog

def test_cog_roundtrip_classes(tmp_path):
    src_da = band(CLASSES)
    path = write_cog(src_da, tmp_path / "c.tif", nodata=NODATA_CLASS, overview_resampling="nearest")
    assert path == tmp_path / "c.tif"
    g = src_da.odc.geobox
    with rasterio.open(path) as src:
        assert src.count == 1
        assert src.dtypes[0] == "uint8"
        assert src.nodata == NODATA_CLASS
        assert src.crs.to_epsg() == 32611
        assert src.transform == g.affine
        assert (src.height, src.width) == g.shape
        np.testing.assert_array_equal(src.read(1), CLASSES)


def test_cog_roundtrip_float_nan_nodata(tmp_path):
    path = write_cog(band(DNBR), tmp_path / "d.tif", nodata=float("nan"), overview_resampling="average")
    with rasterio.open(path) as src:
        assert src.dtypes[0] == "float32"
        assert math.isnan(src.nodata)
        np.testing.assert_array_equal(src.read(1), DNBR)  # NaNs in the same places


def test_cog_float_nan_written_as_numeric_nodata(tmp_path):
    path = write_cog(band(DNBR), tmp_path / "d.tif", nodata=-9999.0, overview_resampling="average")
    with rasterio.open(path) as src:
        arr = src.read(1)
        assert src.nodata == -9999.0
        assert arr.dtype == np.float32
    nan = np.isnan(DNBR)
    assert (arr[nan] == -9999.0).all()
    np.testing.assert_array_equal(arr[~nan], DNBR[~nan])


def test_cog_is_cloud_optimized_with_overviews(tmp_path):
    rows, cols = np.indices((1100, 1100))
    arr = np.where((rows + cols) % 2 == 0, 1, 3).astype(np.uint8)
    path = write_cog(band(arr, chunk=550), tmp_path / "big.tif", nodata=NODATA_CLASS,
                     overview_resampling="nearest", blocksize=256)
    with rasterio.open(path) as src:
        assert src.tags(ns="IMAGE_STRUCTURE").get("LAYOUT") == "COG"
        assert src.block_shapes[0] == (256, 256)
        assert src.overviews(1), "no overviews: slow to view remotely"
    # Overviews of a class raster may only contain classes that exist.
    # Cubic or average would turn this 1/3 checkerboard into 2s.
    with rasterio.open(path, overview_level=0) as ov:
        assert set(np.unique(ov.read(1)).tolist()) <= {1, 3}


def test_cog_passes_rio_cogeo_validation(tmp_path):
    cogeo = pytest.importorskip("rio_cogeo.cogeo")  # optional: pip install rio-cogeo
    arr = np.arange(1100 * 1100, dtype=np.float32).reshape(1100, 1100) / 1e6
    path = write_cog(band(arr, chunk=550), tmp_path / "v.tif", nodata=float("nan"),
                     overview_resampling="average", blocksize=256)
    is_valid, errors, _warnings = cogeo.cog_validate(str(path))
    assert is_valid, errors


def test_overview_resampling_has_no_default():
    param = inspect.signature(write_cog).parameters["overview_resampling"]
    assert param.default is inspect.Parameter.empty


def test_cog_refuses_unknown_resampling(tmp_path):
    with pytest.raises(ValueError):
        write_cog(band(CLASSES), tmp_path / "c.tif", nodata=255, overview_resampling="smooth")


@pytest.mark.parametrize("bad", [float("nan"), 256, -1, 2.5, None])
def test_cog_refuses_nodata_that_does_not_fit_uint8(tmp_path, bad):
    with pytest.raises(ValueError):
        write_cog(band(CLASSES), tmp_path / "c.tif", nodata=bad, overview_resampling="nearest")
    assert listing(tmp_path) == []


def test_cog_refuses_bool(tmp_path):
    with pytest.raises(TypeError):
        write_cog(band(CLASSES > 2), tmp_path / "m.tif", nodata=0, overview_resampling="nearest")


def test_cog_refuses_3d(tmp_path):
    cube = band(CLASSES).expand_dims(time=[0])
    with pytest.raises(ValueError):
        write_cog(cube, tmp_path / "c.tif", nodata=255, overview_resampling="nearest")


def test_cog_tags_round_trip_as_strings(tmp_path):
    tags = {"pre_items": "A,B", "thresholds": (0.1, 0.27), "count": 3}
    path = write_cog(band(CLASSES), tmp_path / "c.tif", nodata=255,
                     overview_resampling="nearest", tags=tags)
    with rasterio.open(path) as src:
        got = src.tags()
    assert got["pre_items"] == "A,B"
    assert got["thresholds"] == str((0.1, 0.27))
    assert got["count"] == "3"


def test_cog_overwrites_existing(tmp_path):
    p = tmp_path / "c.tif"
    write_cog(band(CLASSES), p, nodata=255, overview_resampling="nearest")
    write_cog(band(np.zeros_like(CLASSES)), p, nodata=255, overview_resampling="nearest")
    with rasterio.open(p) as src:
        assert (src.read(1) == 0).all()
    assert listing(tmp_path) == ["c.tif"]


def test_cog_failed_compute_leaves_old_file_untouched(tmp_path):
    p = tmp_path / "c.tif"
    p.write_bytes(b"previous run")
    with pytest.raises(RuntimeError, match="simulated"):
        write_cog(exploding(CLASSES.shape), p, nodata=255, overview_resampling="nearest")
    assert p.read_bytes() == b"previous run"
    assert listing(tmp_path) == ["c.tif"]


def test_cog_does_not_modify_input(tmp_path):
    d = band(DNBR)
    write_cog(d, tmp_path / "d.tif", nodata=-9999.0, overview_resampling="average")
    np.testing.assert_array_equal(d.values, DNBR)  # NaNs still NaN


# ============================================================ 3. write_area_csv

REPORT = AreaReport(
    hectares={0: 10.0, 1: 20.0, 2: 0.0, 3: 30.0, 4: 25.0},
    masked_ha=15.0,
    perimeter_ha=100.0,
    masked_fraction=0.15,
)


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_csv_header_and_rows(tmp_path):
    p = write_area_csv(REPORT, tmp_path / "a.csv")
    assert p == tmp_path / "a.csv"
    rows = read_rows(p)
    assert tuple(rows[0].keys()) == CSV_COLUMNS
    assert [r["class"] for r in rows] == ["0", "1", "2", "3", "4", "255"]
    assert [r["name"] for r in rows] == [*CLASS_NAMES, "not_measured"]
    assert rows[3]["hectares"] == "30.0000"
    assert rows[3]["fraction_of_perimeter"] == "0.3000"
    assert rows[-1]["hectares"] == "15.0000"
    assert rows[-1]["fraction_of_perimeter"] == "0.1500"


def test_csv_fractions_sum_to_one(tmp_path):
    rows = read_rows(write_area_csv(REPORT, tmp_path / "a.csv"))
    assert sum(float(r["fraction_of_perimeter"]) for r in rows) == pytest.approx(1.0, abs=1e-3)
    assert sum(float(r["hectares"]) for r in rows) == pytest.approx(REPORT.perimeter_ha)


def test_csv_unix_line_endings_and_stable_bytes(tmp_path):
    a = write_area_csv(REPORT, tmp_path / "a.csv").read_bytes()
    b = write_area_csv(REPORT, tmp_path / "a.csv").read_bytes()
    assert a == b
    assert b"\r" not in a
    assert a.endswith(b"\n")
    assert listing(tmp_path) == ["a.csv"]


def test_csv_custom_names(tmp_path):
    r = AreaReport({0: 1.0, 1: 2.0}, 1.0, 4.0, 0.25)
    rows = read_rows(write_area_csv(r, tmp_path / "a.csv", class_names=("no", "yes")))
    assert [x["name"] for x in rows] == ["no", "yes", "not_measured"]


def test_csv_refuses_name_count_mismatch(tmp_path):
    r = AreaReport({0: 1.0, 1: 2.0}, 1.0, 4.0, 0.25)
    with pytest.raises(ValueError):
        write_area_csv(r, tmp_path / "a.csv")  # 5 default names, 2 classes


# ============================================================ 4. provenance

def item(item_id, when):
    return {"type": "Feature", "id": item_id, "properties": {"datetime": when}, "assets": {}}


PRE = [item("S2B_11SLT_20241228", "2024-12-28T18:45:20Z"), item("S2B_11SLS_20241228", "2024-12-28T18:45:00Z")]
POST = [item("S2A_11SLS_20250206", "2025-02-06T18:45:00Z")]
CREATED = datetime(2026, 12, 7, 19, 36, tzinfo=timezone.utc)


@pytest.fixture
def cfg(tmp_path):
    perim = tmp_path / "perimeter.geojson"
    perim.write_bytes(b'{"type": "FeatureCollection", "features": []}')
    return FireConfig(
        name="testfire", perimeter=perim,
        fire_start=date(2025, 1, 7), fire_end=date(2025, 1, 31),
        pre_window=(date(2024, 12, 1), date(2025, 1, 6)),
        post_window=(date(2025, 2, 1), date(2025, 2, 28)),
    )


def prov(cfg, **kw):
    args = dict(valid_fraction=0.8, created=CREATED, version="9.9.9")
    args.update(kw)
    return build_provenance(cfg, PRE, POST, REPORT, **args)


def test_provenance_shape(cfg):
    p = prov(cfg)
    assert p["burnsev_version"] == "9.9.9"
    assert p["created"] == "2026-12-07T19:36:00+00:00"
    assert p["fire"] == {
        "name": "testfire", "fire_start": "2025-01-07", "fire_end": "2025-01-31",
        "perimeter_file": "perimeter.geojson", "perimeter_sha256": file_sha256(cfg.perimeter),
    }
    assert p["scenes"] == {
        "collection": COLLECTION,
        "pre": ["S2B_11SLS_20241228", "S2B_11SLT_20241228"],  # sorted
        "post": ["S2A_11SLS_20250206"],
        "pre_date": "2024-12-28", "post_date": "2025-02-06",
    }
    assert p["parameters"] == {
        "thresholds": list(cfg.thresholds), "scl_keep": list(cfg.keep),
        "crs": cfg.crs, "resolution": float(cfg.resolution), "max_cloud": float(cfg.max_cloud),
    }
    assert p["results"] == {
        "valid_fraction": 0.8, "perimeter_ha": 100.0, "masked_ha": 15.0, "masked_fraction": 0.15,
        "hectares": dict(zip(CLASS_NAMES, [10.0, 20.0, 0.0, 30.0, 25.0])),
    }


def test_provenance_is_plain_json(cfg):
    p = prov(cfg)
    assert json.loads(json.dumps(p)) == p  # tuples would come back as lists and fail


def test_provenance_default_version_is_installed_package(cfg):
    p = build_provenance(cfg, PRE, POST, REPORT, valid_fraction=0.8, created=CREATED)
    assert p["burnsev_version"] == package_version()


def test_provenance_deterministic_and_pure(cfg):
    before = json.dumps([PRE, POST])
    assert prov(cfg) == prov(cfg)
    assert json.dumps([PRE, POST]) == before


def test_provenance_refuses_naive_time(cfg):
    with pytest.raises(ValueError):
        prov(cfg, created=datetime(2026, 12, 7, 19, 36))


def test_provenance_refuses_empty_scene_list(cfg):
    with pytest.raises(ValueError):
        build_provenance(cfg, [], POST, REPORT, valid_fraction=0.8, created=CREATED)


# ============================================================ 5. write_json

def test_json_stable_readable_bytes(tmp_path, cfg):
    p = prov(cfg)
    a = write_json(p, tmp_path / "p.json").read_bytes()
    b = write_json(p, tmp_path / "p.json").read_bytes()
    assert a == b
    assert b"\r" not in a
    assert a.endswith(b"\n") and not a.endswith(b"\n\n")
    assert json.loads(a.decode("utf-8")) == p
    assert a.decode("utf-8") == json.dumps(p, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    assert listing(tmp_path) == ["p.json", "perimeter.geojson"]
