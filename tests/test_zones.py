"""Phase 10 test gates: zones and zonal statistics (offline, hand-computed).

The grid: 6 x 6 pixels of 20 m, upper-left corner at (360000, 3770120).
One pixel is 400 m2 = 0.04 ha.
"""
import logging
import math
import os

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
import shapely.ops
from odc.geo.geobox import GeoBox
from odc.geo.xr import wrap_xr
from rasterio.transform import from_origin
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box

from burnsev.crs import CRSMismatchError
from burnsev.severity import NODATA_CLASS, class_areas
from burnsev.zones import (
    METHODS,
    ZONAL_COLUMNS,
    ZONE_COLUMNS,
    export_display_geometry,
    load_zones,
    pixel_weights,
    zonal_class_areas,
)

UTM = "EPSG:32611"
X0, Y0, RES = 360000.0, 3770120.0, 20.0
PIXEL_HA = 0.04


def grid(n=6, crs=UTM, res=RES):
    return GeoBox((n, n), from_origin(X0, Y0, res, res), crs)


def raster(values, crs=UTM, dtype="uint8"):
    values = np.asarray(values, dtype=dtype)
    return wrap_xr(values, grid(len(values), crs))


def px(col0, row0, col1, row1):
    """Box from pixel coordinates: px(0, 0, 2, 2) is the top-left 2 x 2 block."""
    return box(X0 + col0 * RES, Y0 - row1 * RES, X0 + col1 * RES, Y0 - row0 * RES)


def zones(*geoms, ids=None, crs=UTM):
    ids = ids or [f"z{k}" for k in range(len(geoms))]
    return gpd.GeoDataFrame({"zone_id": ids, "zone_type": "t", "name": ids, "area_ha": 1.0},
                            geometry=list(geoms), crs=crs)


def as_array(weights, n=6):
    out = np.zeros((n, n))
    out[weights.row, weights.col] = weights.weight
    return out


def table(df):
    """{(zone_id, class_id): (hectares, masked_hectares)}, zero rows left out."""
    return {(r.zone_id, r.class_id): (round(r.hectares, 9), round(r.masked_hectares, 9))
            for r in df.itertuples() if r.hectares or r.masked_hectares}


# ============================================================ load_zones

def write(tmp_path, gdf, name="zones.gpkg"):
    path = tmp_path / name
    gdf.to_file(path)
    return path


def test_load_zones(zones_file, zones_utm):
    got = load_zones(zones_file, "GEOID", name_col="NAMELSAD", zone_type="census_tract")
    assert list(got.columns) == list(ZONE_COLUMNS)
    assert list(got.index) == [0, 1, 2, 3]
    assert got["zone_id"].tolist() == zones_utm["GEOID"].tolist()  # "06...", zero kept
    assert got["name"].tolist() == zones_utm["NAMELSAD"].tolist()
    assert set(got["zone_type"]) == {"census_tract"}
    assert got.crs.to_epsg() == 4269, "stay in the file's CRS"


def test_load_zones_area_is_the_whole_zone_in_true_hectares(zones_file):
    """510 x 800 m on the UTM map. This far from the zone's middle, UTM lengths
    are 0.016% too short, so the true area is a little larger than 40.8 ha."""
    got = load_zones(zones_file, "GEOID").set_index("zone_id")["area_ha"]
    assert got["06037000100"] == pytest.approx(40.8 / 0.99984**2, rel=5e-5)
    assert got["06037000200"] == pytest.approx(27.6 / 0.99984**2, rel=5e-5)


def test_load_zones_name_defaults_to_id(zones_file):
    got = load_zones(zones_file, "GEOID")
    assert got["name"].tolist() == got["zone_id"].tolist()


def test_load_zones_from_a_zipped_shapefile(tmp_path, zones_utm):
    """What the Census Bureau ships."""
    import zipfile

    folder = tmp_path / "shp"
    folder.mkdir()
    zones_utm.to_crs(4269).to_file(folder / "tracts.shp")
    path = tmp_path / "tracts.zip"
    with zipfile.ZipFile(path, "w") as z:
        for part in folder.iterdir():
            z.write(part, part.name)
    assert load_zones(path, "GEOID")["zone_id"].tolist() == zones_utm["GEOID"].tolist()


def test_load_zones_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope"):
        load_zones(tmp_path / "nope.gpkg", "GEOID")


def test_load_zones_no_crs(tmp_path, zones_utm):
    folder = tmp_path / "s"
    folder.mkdir()
    zones_utm.to_file(folder / "t.shp")
    (folder / "t.prj").unlink()
    with pytest.raises(CRSMismatchError):
        load_zones(folder / "t.shp", "GEOID")


@pytest.mark.parametrize("kwargs, bad", [
    ({"id_col": "GEOID20"}, "GEOID20"),
    ({"id_col": "GEOID", "name_col": "NAMEX"}, "NAMEX"),
])
def test_load_zones_missing_column(zones_file, kwargs, bad):
    with pytest.raises(ValueError, match=bad):
        load_zones(zones_file, **kwargs)


def test_load_zones_refuses_numeric_ids(tmp_path, zones_utm):
    path = write(tmp_path, zones_utm.assign(GEOID=zones_utm["GEOID"].astype("int64")))
    with pytest.raises(ValueError, match="GEOID"):
        load_zones(path, "GEOID")


def test_load_zones_duplicate_id(tmp_path, zones_utm):
    zones_utm.loc[1, "GEOID"] = "06037000900"
    with pytest.raises(ValueError, match="06037000900"):
        load_zones(write(tmp_path, zones_utm), "GEOID")


def test_load_zones_missing_id(tmp_path, zones_utm):
    zones_utm.loc[1, "GEOID"] = None
    with pytest.raises(ValueError):
        load_zones(write(tmp_path, zones_utm), "GEOID")


@pytest.mark.parametrize("bad", [None, Polygon(), Point(360100, 3770000)], ids=["null", "empty", "point"])
def test_load_zones_bad_geometry(tmp_path, zones_utm, bad):
    zones_utm.loc[2, "geometry"] = bad
    with pytest.raises(ValueError, match="06037000300"):
        load_zones(write(tmp_path, zones_utm), "GEOID")


def test_load_zones_repairs_invalid_polygons(tmp_path, zones_utm, caplog):
    """A bow tie: two triangles meeting in one point."""
    x, y = 366000, 3769900
    zones_utm.loc[3, "geometry"] = Polygon([(x, y), (x + 400, y + 400), (x + 400, y), (x, y + 400)])
    path = write(tmp_path, zones_utm)
    with caplog.at_level(logging.WARNING, logger="burnsev"):
        got = load_zones(path, "GEOID")
    assert got.geometry.is_valid.all()
    assert set(got.geom_type) <= {"Polygon", "MultiPolygon"}
    assert got["area_ha"].iloc[3] == pytest.approx(8.0, rel=1e-3)  # 2 x (400 x 200 / 2) m2
    assert "06037000900" in caplog.text


# ============================================================ pixel_weights

@pytest.mark.parametrize("method", METHODS)
def test_weights_whole_pixels(method):
    """GATE: a zone exactly covering 2 x 2 pixels gets exactly 4 pixels."""
    got = pixel_weights(px(1, 2, 3, 4), grid(), method)
    expected = np.zeros((6, 6))
    expected[2:4, 1:3] = 1
    np.testing.assert_allclose(as_array(got), expected, atol=1e-12)
    assert len(got.row) == len(got.col) == len(got.weight) == 4


def test_weights_half_a_pixel():
    """GATE: half a pixel is 200 m2."""
    got = pixel_weights(px(2, 3, 2.5, 4), grid(), "exact")
    assert (got.row.tolist(), got.col.tolist()) == ([3], [2])
    assert got.weight[0] * 400 == pytest.approx(200)


@pytest.mark.parametrize("right, centre", [(2.4, 0), (2.6, 1)])
def test_centre_is_all_or_nothing(right, centre):
    zone = px(2, 3, right, 4)
    assert pixel_weights(zone, grid(), "centre").weight.sum() == centre
    assert pixel_weights(zone, grid(), "exact").weight.sum() == pytest.approx(right - 2)


def test_weights_triangle():
    """The diagonal cuts its pixels in half; below it all is in."""
    zone = Polygon([(X0, Y0), (X0, Y0 - 120), (X0 + 120, Y0 - 120)])
    expected = np.tril(np.ones((6, 6)), -1) + np.eye(6) / 2
    np.testing.assert_allclose(as_array(pixel_weights(zone, grid(), "exact")), expected, atol=1e-9)


def test_weights_hole():
    zone = px(0, 0, 4, 4).difference(px(1, 1, 2.5, 2))
    expected = np.zeros((6, 6))
    expected[:4, :4] = 1
    expected[1, 1], expected[1, 2] = 0, 0.5
    got = pixel_weights(zone, grid(), "exact")
    np.testing.assert_allclose(as_array(got), expected, atol=1e-9)
    assert (got.weight > 0).all() and len(got.weight) == 15


def test_weights_zone_inside_one_pixel():
    zone = px(2.6, 2.6, 2.8, 2.8)  # 4 x 4 m, not over the centre
    assert pixel_weights(zone, grid(), "exact").weight.sum() == pytest.approx(16 / 400)
    assert len(pixel_weights(zone, grid(), "centre").weight) == 0


def test_weights_two_parts_in_one_pixel():
    zone = MultiPolygon([px(2, 2, 2.25, 3), px(2.75, 2, 3, 3)])
    got = pixel_weights(zone, grid(), "exact")
    assert len(got.weight) == 1, "each pixel once"
    assert got.weight[0] == pytest.approx(0.5)


@pytest.mark.parametrize("method", METHODS)
def test_weights_off_the_raster(method):
    half_off = pixel_weights(px(-3, 0, 1, 1), grid(), method)
    assert (half_off.row.tolist(), half_off.col.tolist()) == ([0], [0])
    assert half_off.weight[0] == pytest.approx(1)
    nothing = pixel_weights(px(50, 50, 52, 52), grid(), method)
    assert [len(a) for a in nothing] == [0, 0, 0]


def test_weights_unknown_method():
    with pytest.raises(ValueError, match="all_touched"):
        pixel_weights(px(0, 0, 1, 1), grid(), "all_touched")


def blob(cx=600, cy=-600, r=400, n=200):
    """A wobbly star-shaped polygon with n vertices, for a 60 x 60 grid."""
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    rr = r * (1 + 0.2 * np.sin(5 * a) + 0.05 * np.sin(31 * a))
    return Polygon(np.c_[X0 + cx + rr * np.cos(a), Y0 + cy + rr * np.sin(a)])


def test_exact_weights_add_up_to_the_polygon_area():
    zone = blob()
    exact = pixel_weights(zone, grid(60), "exact").weight.sum() * 400
    centre = pixel_weights(zone, grid(60), "centre").weight.sum() * 400
    assert exact == pytest.approx(zone.area, rel=1e-5)
    assert centre != pytest.approx(zone.area, rel=1e-5)


@pytest.mark.parametrize("method", METHODS)
def test_neighbours_share_every_pixel_exactly_once(method):
    """GATE: no double counting. 25 irregular zones tile the whole raster."""
    rng = np.random.default_rng(10)
    points = shapely.multipoints(np.c_[X0 + rng.uniform(0, 1200, 25), Y0 - rng.uniform(0, 1200, 25)])
    frame = px(0, 0, 60, 60)
    cells = shapely.get_parts(shapely.voronoi_polygons(points, extend_to=frame))
    total = sum(as_array(pixel_weights(c.intersection(frame), grid(60), method), 60) for c in cells)
    np.testing.assert_allclose(total, 1, atol=1e-6)


def test_exact_agrees_with_exactextract(tmp_path):
    """An outside opinion, if you have the library (no wheel for Python 3.15)."""
    ee = pytest.importorskip("exactextract")
    import rasterio

    path = tmp_path / "ones.tif"
    with rasterio.open(path, "w", driver="GTiff", height=60, width=60, count=1, dtype="uint8",
                       crs=UTM, transform=from_origin(X0, Y0, RES, RES)) as dst:
        dst.write(np.ones((1, 60, 60), "uint8"))
    zone = blob()
    out = ee.exact_extract(str(path), gpd.GeoDataFrame(geometry=[zone], crs=UTM),
                           ["cell_id", "coverage"], output="pandas")
    theirs = np.zeros(3600)
    theirs[out["cell_id"][0]] = out["coverage"][0]
    ours = as_array(pixel_weights(zone, grid(60), "exact"), 60)
    np.testing.assert_allclose(ours, theirs.reshape(60, 60), atol=1e-4)


# ============================================================ zonal_class_areas

CLASSES = np.array([
    [0, 0, 1, 1, 2, 2],
    [0, 0, 1, 1, 2, 2],
    [3, 3, 4, 4, 255, 255],
    [3, 3, 4, 4, 255, 255],
    [0, 1, 2, 3, 4, 255],
    [0, 1, 2, 3, 4, 255],
])


@pytest.mark.parametrize("method", METHODS)
def test_zonal_hand_computed(method):
    left, right = px(0, 0, 3, 4), px(3, 0, 6, 4)  # the border at column 3 is a pixel edge
    got = zonal_class_areas(raster(CLASSES), zones(left, right), method=method)
    assert list(got.columns) == list(ZONAL_COLUMNS)
    assert table(got) == {
        ("z0", 0): (0.16, 0.0), ("z0", 1): (0.08, 0.0), ("z0", 3): (0.16, 0.0), ("z0", 4): (0.08, 0.0),
        ("z1", 1): (0.08, 0.0), ("z1", 2): (0.16, 0.0), ("z1", 4): (0.08, 0.0),
        ("z1", NODATA_CLASS): (0.0, 0.16),
    }


def test_zonal_rows_match_the_fact_table_layout():
    """Every class has a row, in order, then the not-measured row. Zones in input order."""
    got = zonal_class_areas(raster(CLASSES), zones(px(3, 0, 6, 4), px(0, 0, 3, 4), ids=["b", "a"]))
    assert got["zone_id"].tolist() == ["b"] * 6 + ["a"] * 6
    assert got["class_id"].tolist() == [0, 1, 2, 3, 4, NODATA_CLASS] * 2


def test_zonal_splits_edge_pixels():
    """Column 4 (class 4 in rows 4-5) is shared 30 / 70."""
    a, b = px(4, 4, 4.3, 6), px(4.3, 4, 5, 6)
    got = table(zonal_class_areas(raster(CLASSES), zones(a, b)))
    assert got == {("z0", 4): (0.024, 0.0), ("z1", 4): (0.056, 0.0)}
    got = table(zonal_class_areas(raster(CLASSES), zones(a, b), method="centre"))
    assert got == {("z1", 4): (0.08, 0.0)}


def test_zonal_within_counts_only_the_fire():
    within = raster(np.zeros((6, 6)), dtype=bool)
    within.values[1:3, 1:3] = True
    got = table(zonal_class_areas(raster(CLASSES), zones(px(0, 0, 2, 6), px(2, 0, 6, 6)), within=within))
    assert got == {("z0", 0): (0.04, 0.0), ("z0", 3): (0.04, 0.0),
                   ("z1", 1): (0.04, 0.0), ("z1", 4): (0.04, 0.0)}


@pytest.mark.parametrize("method", METHODS)
def test_zonal_zones_add_up_to_the_fire(method):
    """GATE: a slanted border, and still SUM over zones == Phase 4's class_areas."""
    split = LineString([(X0 + 33, Y0 + 5), (X0 + 87, Y0 - 125)])
    parts = shapely.get_parts(shapely.ops.split(px(0, 0, 6, 6), split))
    mask = raster(np.ones((6, 6)), dtype=bool)
    mask.values[0, :] = False
    expected = class_areas(raster(CLASSES), mask)
    got = zonal_class_areas(raster(CLASSES), zones(*parts), within=mask, method=method)
    sums = got.groupby("class_id")[["hectares", "masked_hectares"]].sum()
    for class_id, ha in expected.hectares.items():
        assert sums.loc[class_id, "hectares"] == pytest.approx(ha)
    assert sums.loc[NODATA_CLASS, "masked_hectares"] == pytest.approx(expected.masked_ha)


def test_zonal_untouched_zones_have_no_rows():
    within = raster(np.zeros((6, 6)), dtype=bool)
    within.values[0, 0] = True
    zs = zones(px(0, 0, 1, 1), px(3, 3, 4, 4), px(90, 90, 91, 91))  # in, not burned, off the raster
    got = zonal_class_areas(raster(CLASSES), zs, within=within)
    assert set(got["zone_id"]) == {"z0"}
    nothing = zonal_class_areas(raster(CLASSES), zs.iloc[1:], within=within)
    assert len(nothing) == 0 and list(nothing.columns) == list(ZONAL_COLUMNS)


def test_zonal_fully_masked_zone_keeps_its_rows():
    """Not measured is not the same as not burned."""
    got = zonal_class_areas(raster(CLASSES), zones(px(4, 2, 6, 4)))
    assert len(got) == 6 and table(got) == {("z0", NODATA_CLASS): (0.0, 0.16)}


def test_zonal_overlapping_zones():
    with pytest.raises(ValueError, match="(?i)overlap"):
        zonal_class_areas(raster(CLASSES), zones(px(0, 0, 3, 3), px(2, 2, 4, 4)))
    with pytest.raises(ValueError, match="(?i)overlap"):  # by a tenth of a pixel
        zonal_class_areas(raster(CLASSES), zones(px(0, 0, 2.1, 3), px(2, 0, 4, 3)))


def test_zonal_tolerates_millimetre_overlaps():
    mm = 0.001 / RES
    zonal_class_areas(raster(CLASSES), zones(px(0, 0, 2 + mm, 3), px(2, 0, 4, 3)))


def test_zonal_overlap_outside_the_fire_does_not_matter():
    within = raster(np.zeros((6, 6)), dtype=bool)
    within.values[0, 0] = True
    zonal_class_areas(raster(CLASSES), zones(px(0, 0, 3, 3), px(2, 2, 4, 4)), within=within)


@pytest.mark.parametrize("crs", ["EPSG:32610", "EPSG:4326", None])
def test_zonal_crs_mismatch(crs):
    """GATE: assert before overlay."""
    with pytest.raises(CRSMismatchError):
        zonal_class_areas(raster(CLASSES), zones(px(0, 0, 1, 1), crs=crs))


def test_zonal_needs_metres():
    degrees = wrap_xr(CLASSES.astype("uint8"), GeoBox((6, 6), from_origin(-118, 34, 0.01, 0.01), "EPSG:4326"))
    with pytest.raises(ValueError):
        zonal_class_areas(degrees, zones(box(-118, 33.9, -117.9, 34), crs="EPSG:4326"))


def test_zonal_wrong_dtype():
    with pytest.raises(TypeError):
        zonal_class_areas(raster(CLASSES, dtype="float32"), zones(px(0, 0, 1, 1)))


def test_zonal_within_on_another_grid():
    shifted = wrap_xr(np.ones((6, 6), bool), GeoBox((6, 6), from_origin(X0 + 20, Y0, RES, RES), UTM))
    with pytest.raises(ValueError):
        zonal_class_areas(raster(CLASSES), zones(px(0, 0, 1, 1)), within=shifted)


def test_zonal_unexpected_class():
    values = CLASSES.copy()
    values[0, 0] = 9
    with pytest.raises(ValueError, match="9"):
        zonal_class_areas(raster(values), zones(px(0, 0, 2, 2)))
    within = raster(np.ones((6, 6)), dtype=bool)
    within.values[0, 0] = False
    zonal_class_areas(raster(values), zones(px(0, 0, 2, 2)), within=within)  # not counted, fine


def test_zonal_does_not_modify_its_inputs():
    classes, zs = raster(CLASSES), zones(px(0, 0, 3, 3), px(3, 0, 6, 3))
    before = zs.copy(deep=True)
    zonal_class_areas(classes, zs)
    np.testing.assert_array_equal(classes.values, CLASSES)
    pd.testing.assert_frame_equal(pd.DataFrame(zs), pd.DataFrame(before))


# ============================================================ export_display_geometry

def wiggly_neighbours():
    """Three zones, 3 km wide, sharing borders with a 5 m wobble every 50 m."""
    s = np.arange(0, 3001, 25.0)
    wobble = np.where(np.arange(len(s)) % 2, 5.0, -5.0)
    wobble[[0, -1]] = 0
    v = np.c_[X0 + 1500 + wobble, Y0 - s]          # top to bottom, in the middle
    k = len(s) // 2
    h = np.c_[X0 + 1500 + s[: k + 1], Y0 - 1500 + wobble[: k + 1]]  # middle to the right
    h[0], h[-1] = v[k], (X0 + 3000, Y0 - 1500)
    west = Polygon([(X0, Y0), *v, (X0, Y0 - 3000)])
    north = Polygon([*v[: k + 1], *h[1:], (X0 + 3000, Y0)])
    south = Polygon([*v[k:], (X0 + 3000, Y0 - 3000), *h[1:][::-1]])
    return zones(west, north, south, ids=["w", "n", "s"])


def test_the_wiggly_zones_are_a_clean_tiling():
    """Checks the fixture, not your code."""
    zs = wiggly_neighbours()
    assert zs.is_valid.all() and zs.geometry.is_valid_coverage()


@pytest.fixture
def exported(tmp_path):
    path = tmp_path / "zones.geojson"
    assert export_display_geometry(wiggly_neighbours(), path, tolerance_m=30) == path
    return gpd.read_file(path)


def test_display_format(exported, tmp_path):
    """GATE: valid, EPSG:4326, one feature per zone_id."""
    assert exported.crs.to_epsg() == 4326
    assert exported["zone_id"].tolist() == ["w", "n", "s"]
    assert sorted(exported.columns) == ["geometry", "name", "zone_id"]
    assert exported.is_valid.all()
    minx, miny, maxx, maxy = exported.total_bounds
    assert -118.6 < minx < maxx < -118.4 and 34.0 < miny < maxy < 34.1
    assert os.listdir(tmp_path) == ["zones.geojson"]  # no temporary file left


def test_display_is_simpler_but_still_right(exported):
    before = wiggly_neighbours()
    points = shapely.get_num_coordinates
    assert points(exported.geometry.values).sum() < points(before.geometry.values).sum() / 5
    after = exported.to_crs(UTM)
    for a, b in zip(after.geometry, before.geometry):
        assert a.area == pytest.approx(b.area, rel=0.01)


def test_display_neighbours_still_fit_together(exported):
    after = exported.to_crs(UTM)
    whole = after.union_all()
    assert whole.area == pytest.approx(after.area.sum(), abs=1), "zones overlap"
    assert whole.geom_type == "Polygon" and not whole.interiors, "gaps between zones"
    assert whole.area == pytest.approx(9e6, rel=1e-3)


def test_display_tolerance_is_in_metres(tmp_path):
    """1 m keeps a 5 m wobble."""
    path = export_display_geometry(wiggly_neighbours(), tmp_path / "z.geojson", tolerance_m=1)
    kept = shapely.get_num_coordinates(gpd.read_file(path).geometry.values).sum()
    assert kept == shapely.get_num_coordinates(wiggly_neighbours().geometry.values).sum()


def test_display_accepts_zones_in_degrees(tmp_path, exported):
    path = export_display_geometry(wiggly_neighbours().to_crs(4269), tmp_path / "d.geojson", tolerance_m=30)
    got = gpd.read_file(path).to_crs(UTM)
    for a, b in zip(got.geometry, exported.to_crs(UTM).geometry):
        assert a.symmetric_difference(b).area < 0.001 * b.area


def test_display_overwrites_and_leaves_the_input_alone(tmp_path):
    path = tmp_path / "z.geojson"
    path.write_text("old")
    zs = wiggly_neighbours()
    before = zs.copy(deep=True)
    export_display_geometry(zs, path)
    assert len(gpd.read_file(path)) == 3
    assert zs.crs == before.crs and zs.geometry.geom_equals_exact(before.geometry, 0).all()


def test_display_failed_write_keeps_the_old_file(tmp_path, monkeypatch):
    path = tmp_path / "z.geojson"
    path.write_text("old")

    def half_a_file(self, filename, *args, **kwargs):
        with open(filename, "w") as f:
            f.write("{")
        raise OSError("disk full")

    monkeypatch.setattr(gpd.GeoDataFrame, "to_file", half_a_file)
    with pytest.raises(OSError, match="disk full"):
        export_display_geometry(wiggly_neighbours(), path)
    assert path.read_text() == "old" and os.listdir(tmp_path) == ["z.geojson"]


@pytest.mark.parametrize("tolerance", [-1.0, float("nan"), float("inf")])
def test_display_bad_tolerance(tmp_path, tolerance):
    with pytest.raises(ValueError):
        export_display_geometry(wiggly_neighbours(), tmp_path / "z.geojson", tolerance_m=tolerance)
    assert os.listdir(tmp_path) == []


def test_display_needs_zones_and_a_crs(tmp_path):
    with pytest.raises(ValueError):
        export_display_geometry(wiggly_neighbours().iloc[:0], tmp_path / "z.geojson")
    with pytest.raises(CRSMismatchError):
        export_display_geometry(wiggly_neighbours().set_crs(None, allow_override=True), tmp_path / "z.geojson")
