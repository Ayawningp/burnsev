"""Phase 12 test gates: the Power BI map shapes (offline, hand-computed)."""
import json
import runpy
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import Polygon, box

from burnsev.crs import CRSMismatchError

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "make_map_shapes.py"
M = runpy.run_path(str(SCRIPT))
CRS = "EPSG:5070"
X, Y = -2_050_000, 1_450_000  # Los Angeles, metres


def zones(crs=CRS):
    """Two 1 km squares side by side, and one far away."""
    return gpd.GeoDataFrame(
        {"zone_id": ["06001", "06002", "06003"], "name": ["A", "B", "C"]},
        geometry=[box(X, Y, X + 1000, Y + 1000),
                  box(X + 1000, Y, X + 2000, Y + 1000),
                  box(X + 9000, Y, X + 9900, Y + 1000)], crs=crs)


# all of A's right half, and B's left quarter
FIRE = gpd.GeoSeries([box(X + 500, Y, X + 1250, Y + 1000)], crs=CRS)


def test_clip_keeps_only_the_part_inside_the_fire():
    got = M["clip_zones"](zones(), FIRE)
    assert list(got.zone_id) == ["06001", "06002"]
    assert list(got.area / 1e4) == pytest.approx([50, 25])


def test_clip_refuses_a_missing_crs():
    with pytest.raises(CRSMismatchError):
        M["clip_zones"](zones(crs=None), FIRE)


def test_area_check_passes_and_fails():
    clipped = M["clip_zones"](zones(), FIRE)
    M["check_areas"](clipped, {"06001": 50.0, "06002": 25.0})
    with pytest.raises(ValueError, match="06002"):
        M["check_areas"](clipped, {"06001": 50.0, "06002": 30.0})
    with pytest.raises(ValueError, match="06003"):
        M["check_areas"](clipped, {"06001": 50.0, "06002": 25.0, "06003": 40.0})


def decode(topo):
    """Rebuild each polygon from its arcs."""
    out = {}
    for g in topo["objects"]["zones"]["geometries"]:
        polys = g["arcs"] if g["type"] == "MultiPolygon" else [g["arcs"]]
        out[g["properties"]["zone_id"]] = [
            [topo["arcs"][ring[0]] for ring in rings] for rings in polys]
    return out


def test_topojson_round_trips_with_text_ids_and_clockwise_shells():
    holed = Polygon([(0, 0), (4, 0), (4, 4), (0, 4)], [[(1, 1), (2, 1), (2, 2), (1, 2)]])
    gdf = gpd.GeoDataFrame({"zone_id": ["06001"], "name": ["A"]}, geometry=[holed], crs="EPSG:4326")
    topo = json.loads(json.dumps(M["to_topojson"](gdf)))
    assert topo["type"] == "Topology"
    [[shell, hole]] = decode(topo)["06001"]
    assert Polygon(shell, [hole]).equals(holed)
    assert not Polygon(shell).exterior.is_ccw  # d3 fills a counterclockwise shell inside out
    assert Polygon(hole).exterior.is_ccw


def test_topojson_refuses_metres():
    with pytest.raises(CRSMismatchError):
        M["to_topojson"](zones())
