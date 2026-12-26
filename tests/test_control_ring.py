"""Phase 11 test gates: is the control ring clean? (offline, hand-computed)"""
import json
import runpy
import sys
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import box

from burnsev.crs import CRSMismatchError
from burnsev.indices import overlap_ha

UTM = "EPSG:32611"
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "fetch_perimeters.py"


def series(*geoms, crs=UTM):
    return gpd.GeoSeries(list(geoms), crs=crs)


# ============================================================ overlap_ha

LAND = series(box(360000, 3770000, 361000, 3771000))  # 1 km2 = 100 ha


def test_overlap_in_hectares():
    assert overlap_ha(LAND, series(box(360800, 3770000, 362000, 3771000))) == pytest.approx(20)


def test_overlap_none():
    assert overlap_ha(LAND, series(box(370000, 3770000, 371000, 3771000))) == 0


def test_overlap_counts_shared_ground_once():
    """Two copies of the same polygon are still one piece of land."""
    half = box(360000, 3770000, 360500, 3771000)
    assert overlap_ha(LAND, series(half, half)) == pytest.approx(50)


def test_overlap_checks_the_crs():
    with pytest.raises(CRSMismatchError):
        overlap_ha(LAND, LAND.to_crs(4326))
    with pytest.raises(ValueError):  # degrees squared are not hectares
        overlap_ha(LAND.to_crs(4326), LAND.to_crs(4326))


# ============================================================ fetch_perimeters.py

@pytest.fixture
def fetch(monkeypatch, tmp_path):
    """Run the script with a fake service; returns the ids it asked for."""
    asked = []

    def run(*argv, acres=None):
        script = runpy.run_path(str(SCRIPT))
        by_unique = {unique: size for unique, size in script["FIRES"].values()}

        def fake(unique_id):
            asked.append(unique_id)
            return {"type": "FeatureCollection", "features": [
                {"type": "Feature", "geometry": None,
                 "properties": {"poly_GISAcres": acres or by_unique[unique_id]}}]}

        monkeypatch.setitem(script["main"].__globals__, "fetch", fake)
        monkeypatch.setitem(script["main"].__globals__, "DATA", tmp_path)
        monkeypatch.setattr(sys, "argv", ["fetch_perimeters.py", *argv])
        script["main"]()
        return sorted(p.name for p in tmp_path.iterdir())

    run.asked = asked
    return run


def test_fetch_only_the_named_fire(fetch, tmp_path):
    """The other perimeters stay as they are: their hash is in every provenance.json."""
    assert fetch("franklin_2024") == ["franklin_2024_perimeter.geojson"]
    assert fetch.asked == ["2024-CALAC-434928"]
    assert len(json.loads((tmp_path / "franklin_2024_perimeter.geojson").read_text())["features"]) == 1


def test_fetch_all_by_default(fetch):
    assert len(fetch()) == 4


def test_fetch_unknown_fire(fetch, capsys):
    with pytest.raises(SystemExit):
        fetch("frankln_2024")
    assert fetch.asked == [] and "franklin_2024" in capsys.readouterr().err


def test_fetch_refuses_another_fire_of_the_wrong_size(fetch, tmp_path):
    with pytest.raises(RuntimeError, match="franklin_2024"):
        fetch("franklin_2024", acres=99)
    assert list(tmp_path.iterdir()) == []
