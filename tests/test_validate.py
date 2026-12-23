"""Phase 7 test gates: validating severity against reference data (offline).

The synthetic world: a 4 x 4 class raster, 20 m pixels, EPSG:32611,
top-left corner at (360000, 3770400):

           col 0   col 1   col 2   col 3
    row 0    0       0       1       1
    row 1    0       2       2       1
    row 2    3       3       4      255
    row 3    4       4       4      255      (255 = NoData)

Nine hand-placed reference points (pixel centres unless noted), with the
test crosswalk  0 -> none, 1/2 -> low, 3/4 -> high:

    id  pixel     class  predicted  reference (DINS-ish)   agreement
    p1  (0, 0)      0    none       No Damage   -> none     none/none
    p2  (0, 2)      1    low        No Damage   -> none     none/low
    p3  (1, 1)      2    low        Minor       -> low      low/low
    p4  (1, 3)      1    low        Destroyed   -> high     high/low
    p5  (2, 0)      3    high       Destroyed   -> high     high/high
    p6  (3, 2)      4    high       Destroyed   -> high     high/high
    p7  (2, 3)    255    NoData     Destroyed               unmeasurable
    p8  off-grid     -   outside    Minor                   unmeasurable
    p9  (3, 0)      4    high       Minor       -> low      low/high
    p10 (0, 1)      0    none       Inaccessible            excluded

Hand-computed confusion matrix on the 7 measurable points
(rows reference, columns predicted):

              none  low  high
    none        1    1    0
    low         0    1    1
    high        0    1    2

    overall = 4/7
    PA: none 1/2, low 1/2, high 2/3
    UA: none 1/1, low 1/3, high 2/3
"""
import socket
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from affine import Affine
from odc.geo.geobox import GeoBox
from odc.geo.xr import wrap_xr
from shapely.geometry import LineString, MultiPoint, Point, box

from burnsev.crs import CRSMismatchError
from burnsev.severity import NODATA_CLASS
from burnsev.validate import (
    FACT_CONFUSION_COLUMNS,
    OUTSIDE,
    UNMEASURABLE,
    AccuracyReport,
    Crosswalk,
    accuracy_by_group,
    accuracy_report,
    INCIDENT_COL,
    apply_crosswalk,
    clip_to_perimeter,
    confusion,
    fact_table,
    flag_within,
    load_crosswalk,
    load_reference,
    open_classes,
    sample_classes,
    select_incident,
    to_fact_confusion,
    validate_points,
    write_parquet,
)

REPO = Path(__file__).resolve().parents[1]
UTM = "EPSG:32611"
X0, Y0, RES = 360000.0, 3770400.0, 20.0
LABELS = ("none", "low", "high")

CLASSES4 = np.array(
    [[0, 0, 1, 1],
     [0, 2, 2, 1],
     [3, 3, 4, 255],
     [4, 4, 4, 255]],
    dtype=np.uint8,
)

TEST_CROSSWALK = Crosswalk(
    labels=LABELS,
    reference={"No Damage": "none", "Minor": "low", "Destroyed": "high"},
    predicted={0: "none", 1: "low", 2: "low", 3: "high", 4: "high"},
    skip=("Inaccessible",),
)


def centre(row, col):
    return X0 + RES * col + RES / 2, Y0 - RES * row - RES / 2


# id -> (x, y, reference label)
POINTS = {
    "p1": (*centre(0, 0), "No Damage"),
    "p2": (*centre(0, 2), "No Damage"),
    "p3": (*centre(1, 1), "Minor"),
    "p4": (*centre(1, 3), "Destroyed"),
    "p5": (*centre(2, 0), "Destroyed"),
    "p6": (*centre(3, 2), "Destroyed"),
    "p7": (*centre(2, 3), "Destroyed"),
    "p8": (X0 - 50.0, Y0 - 30.0, "Minor"),  # 50 m west of the raster
    "p9": (*centre(3, 0), "Minor"),
    "p10": (*centre(0, 1), "Inaccessible"),
}
EXPECTED_CLASS = {
    "p1": 0, "p2": 1, "p3": 2, "p4": 1, "p5": 3, "p6": 4,
    "p7": NODATA_CLASS, "p8": OUTSIDE, "p9": 4, "p10": 0,
}
EXPECTED_MATRIX = pd.DataFrame(
    [[1, 1, 0], [0, 1, 1], [0, 1, 2]],
    index=pd.Index(LABELS, name="reference"),
    columns=pd.Index(LABELS, name="predicted"),
    dtype="int64",
)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise RuntimeError("network access attempted in an offline test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def class_raster(arr=CLASSES4, crs=UTM):
    g = GeoBox(arr.shape, Affine(RES, 0, X0, 0, -RES, Y0), crs)
    return wrap_xr(arr, g)


def points_utm(ids=None):
    ids = list(POINTS) if ids is None else ids
    return gpd.GeoDataFrame(
        {"DAMAGE": [POINTS[i][2] for i in ids]},
        geometry=[Point(POINTS[i][0], POINTS[i][1]) for i in ids],
        index=pd.Index(ids, name="point_id"),
        crs=UTM,
    )


def xy_points(coords, crs=UTM):
    return gpd.GeoDataFrame(geometry=[Point(x, y) for x, y in coords], crs=crs)


def agreement_inputs():
    """The full chain on the synthetic data, as the live script would run it."""
    pts = points_utm()
    predicted_ids = sample_classes(pts, class_raster())
    ref = apply_crosswalk(pts["DAMAGE"], TEST_CROSSWALK.reference, missing=TEST_CROSSWALK.skip)
    pred = apply_crosswalk(predicted_ids, TEST_CROSSWALK.predicted, missing=UNMEASURABLE)
    return ref, pred


# ============================================================ 0. load_crosswalk (done for you)

def write_toml(tmp_path, text):
    p = tmp_path / "cw.toml"
    p.write_text(text, encoding="utf-8")
    return p


GOOD_TOML = """
labels = ["none", "low", "high"]
skip = ["Inaccessible"]
[reference]
"No Damage" = "none"
"Minor" = "low"
"Destroyed" = "high"
[predicted]
0 = "none"
1 = "low"
2 = "low"
3 = "high"
4 = "high"
"""


def test_crosswalk_loads(tmp_path):
    assert load_crosswalk(write_toml(tmp_path, GOOD_TOML)) == TEST_CROSSWALK


def test_crosswalk_rejects_unfilled_entry(tmp_path):
    with pytest.raises(ValueError, match="Fill it in"):
        load_crosswalk(write_toml(tmp_path, GOOD_TOML.replace('4 = "high"', '4 = ""')))


def test_crosswalk_requires_every_class(tmp_path):
    with pytest.raises(ValueError, match="exactly the classes"):
        load_crosswalk(write_toml(tmp_path, GOOD_TOML.replace('4 = "high"\n', "")))


def test_repo_crosswalk_is_filled_in():
    """Your written-down crosswalk. Fails until you fill configs/crosswalk_dins.toml."""
    cw = load_crosswalk(REPO / "configs" / "crosswalk_dins.toml")
    assert set(cw.predicted) == {0, 1, 2, 3, 4}


# ============================================================ 1. load_reference

def test_load_reference_roundtrip(tmp_path):
    path = tmp_path / "ref.gpkg"
    points_utm().to_file(path, driver="GPKG")
    gdf = load_reference(path, "DAMAGE")
    assert gdf.crs == UTM  # kept in the file's own CRS
    assert len(gdf) == len(POINTS)
    assert list(gdf["DAMAGE"]) == [v[2] for v in POINTS.values()]


def test_load_reference_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.geojson"):
        load_reference(tmp_path / "nope.geojson", "DAMAGE")


def test_load_reference_no_crs_raises(tmp_path):
    path = tmp_path / "ref.shp"
    points_utm().reset_index(drop=True).to_file(path)
    path.with_suffix(".prj").unlink()  # the classic way to lose a CRS
    with pytest.raises(CRSMismatchError):
        load_reference(path, "DAMAGE")


def test_load_reference_missing_label_col(tmp_path):
    path = tmp_path / "ref.gpkg"
    points_utm().to_file(path, driver="GPKG")
    with pytest.raises(ValueError, match="DMAGE"):
        load_reference(path, "DMAGE")


@pytest.mark.parametrize(
    "geom",
    [box(X0, Y0 - 20, X0 + 20, Y0), MultiPoint([(X0, Y0), (X0 + 1, Y0)]), Point()],
    ids=["polygon", "multipoint", "empty"],
)
def test_load_reference_rejects_non_points(tmp_path, geom):
    gdf = points_utm(["p1", "p2"])
    gdf.loc["p2", "geometry"] = geom
    path = tmp_path / "ref.gpkg"
    gdf.to_file(path, driver="GPKG")
    with pytest.raises(ValueError):
        load_reference(path, "DAMAGE")


# ============================================================ 2. sample_classes

def test_sample_hand_placed_points():
    pts = points_utm()
    out = sample_classes(pts, class_raster())
    assert isinstance(out, pd.Series)
    assert out.name == "predicted_class"
    assert out.dtype == np.int16
    assert out.index.equals(pts.index)
    assert out.to_dict() == EXPECTED_CLASS


def test_sample_4326_points_match_utm_points():
    """Gate: points in EPSG:4326 hit the same pixels as pre-reprojected ones."""
    utm = points_utm()
    ll = utm.to_crs(4326)
    pd.testing.assert_series_equal(
        sample_classes(ll, class_raster()), sample_classes(utm, class_raster())
    )


def test_sample_does_not_touch_caller_points():
    ll = points_utm().to_crs(4326)
    before = ll.copy()
    sample_classes(ll, class_raster())
    assert ll.crs.to_epsg() == 4326
    assert ll.geom_equals(before).all()


def test_sample_points_without_crs_raise():
    pts = points_utm().set_crs(None, allow_override=True)
    with pytest.raises(CRSMismatchError):
        sample_classes(pts, class_raster())


def test_sample_raster_without_crs_raises():
    arr = xr_without_crs()
    with pytest.raises(CRSMismatchError):
        sample_classes(points_utm(), arr)


def xr_without_crs():
    import xarray as xr

    return xr.DataArray(CLASSES4, dims=("y", "x"))


def test_sample_rejects_float_raster():
    dnbr_like = class_raster(CLASSES4.astype(np.float32))
    with pytest.raises(TypeError):
        sample_classes(points_utm(), dnbr_like)


def test_sample_rejects_non_point_geometry():
    gdf = gpd.GeoDataFrame(geometry=[LineString([(X0 + 5, Y0 - 5), (X0 + 50, Y0 - 50)])], crs=UTM)
    with pytest.raises(ValueError):
        sample_classes(gdf, class_raster())


def test_sample_edge_convention():
    """Shared edges go right/down; the outer right and bottom edges are outside."""
    coords = [
        (X0 + 20, Y0 - 20),   # top-left corner of pixel (1, 1) -> class 2
        (X0, Y0),             # top-left corner of the raster -> class 0
        (X0 + 80, Y0 - 10),   # outer right edge -> outside
        (X0 + 10, Y0 - 80),   # outer bottom edge -> outside
        (X0 + 10, Y0 + 5),    # 5 m above the top -> outside
    ]
    out = sample_classes(xy_points(coords), class_raster())
    assert out.tolist() == [2, 0, OUTSIDE, OUTSIDE, OUTSIDE]


def test_sample_keeps_unmeasurable_points():
    out = sample_classes(points_utm(), class_raster())
    assert len(out) == len(POINTS)  # nothing dropped
    assert (out == NODATA_CLASS).sum() == 1
    assert (out == OUTSIDE).sum() == 1


# ============================================================ 3. apply_crosswalk

def test_crosswalk_maps_both_sides():
    ref, pred = agreement_inputs()
    assert ref.dtype == "string" and pred.dtype == "string"
    assert ref["p1"] == "none" and ref["p4"] == "high" and ref["p9"] == "low"
    assert pred["p3"] == "low" and pred["p6"] == "high"
    assert ref.isna().tolist() == [i == "p10" for i in POINTS]
    assert pred.isna().tolist() == [i in ("p7", "p8") for i in POINTS]


def test_crosswalk_keeps_index_and_name():
    s = pd.Series(["Minor", "Destroyed"], index=["a", "b"], name="DAMAGE")
    out = apply_crosswalk(s, TEST_CROSSWALK.reference)
    assert out.index.tolist() == ["a", "b"]
    assert out.name == "DAMAGE"


def test_crosswalk_unknown_label_raises():
    s = pd.Series(["Minor", "Major (26-50%)"])
    with pytest.raises(ValueError, match=r"Major \(26-50%\)"):
        apply_crosswalk(s, TEST_CROSSWALK.reference)


def test_crosswalk_unknown_class_id_raises():
    s = pd.Series([0, 1, 7], dtype="int16")
    with pytest.raises(ValueError, match="7"):
        apply_crosswalk(s, TEST_CROSSWALK.predicted, missing=UNMEASURABLE)


# ============================================================ 4. confusion

def test_confusion_hand_computed():
    ref, pred = agreement_inputs()
    keep = ref.notna() & pred.notna()
    m = confusion(ref[keep], pred[keep], LABELS)
    pd.testing.assert_frame_equal(m, EXPECTED_MATRIX)


def test_confusion_sums_equal_measurable_points():
    ref, pred = agreement_inputs()
    keep = ref.notna() & pred.notna()
    m = confusion(ref[keep], pred[keep], LABELS)
    assert m.to_numpy().sum() == keep.sum() == 7
    assert m.sum(axis=1).tolist() == ref[keep].value_counts().reindex(LABELS, fill_value=0).tolist()
    assert m.sum(axis=0).tolist() == pred[keep].value_counts().reindex(LABELS, fill_value=0).tolist()


def test_confusion_keeps_absent_labels():
    s = pd.Series(["none", "none"], dtype="string")
    m = confusion(s, s, LABELS)
    assert m.shape == (3, 3)
    assert m.loc["none", "none"] == 2 and m.to_numpy().sum() == 2


def test_confusion_is_strict_about_missing_values():
    ref, pred = agreement_inputs()
    with pytest.raises(ValueError):
        confusion(ref, pred, LABELS)  # still holds the unmeasurable points


def test_confusion_rejects_unknown_label():
    s = pd.Series(["none", "medium"], dtype="string")
    with pytest.raises(ValueError, match="medium"):
        confusion(s, s, LABELS)


def test_confusion_rejects_misaligned_index():
    a = pd.Series(["none", "low"], index=["x", "y"], dtype="string")
    b = pd.Series(["low", "none"], index=["y", "x"], dtype="string")
    with pytest.raises(ValueError):
        confusion(a, b, LABELS)


# ============================================================ 5. accuracy_report

def test_report_hand_computed():
    rep = accuracy_report(*agreement_inputs(), LABELS)
    assert isinstance(rep, AccuracyReport)
    pd.testing.assert_frame_equal(rep.matrix, EXPECTED_MATRIX)
    assert rep.overall == pytest.approx(4 / 7)
    assert rep.producers == pytest.approx({"none": 1 / 2, "low": 1 / 2, "high": 2 / 3})
    assert rep.users == pytest.approx({"none": 1.0, "low": 1 / 3, "high": 2 / 3})
    assert (rep.n_measurable, rep.n_unmeasurable, rep.n_excluded) == (7, 2, 1)
    assert all(type(v) is float for v in [rep.overall, *rep.producers.values(), *rep.users.values()])


def test_report_counts_add_up():
    ref, pred = agreement_inputs()
    rep = accuracy_report(ref, pred, LABELS)
    assert rep.n_measurable + rep.n_unmeasurable + rep.n_excluded == len(ref)


def test_report_missing_on_both_sides_is_excluded():
    ref = pd.Series(["none", pd.NA, "low"], dtype="string")
    pred = pd.Series(["none", pd.NA, pd.NA], dtype="string")
    rep = accuracy_report(ref, pred, LABELS)
    assert (rep.n_measurable, rep.n_unmeasurable, rep.n_excluded) == (1, 1, 1)


def test_report_zero_sums_give_nan_without_warning():
    s = pd.Series(["none", "none"], dtype="string")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rep = accuracy_report(s, s, LABELS)
    assert rep.producers["none"] == 1.0
    assert np.isnan(rep.producers["low"]) and np.isnan(rep.users["high"])


def test_report_no_measurable_points_raises():
    ref = pd.Series(["none", "low"], dtype="string")
    pred = pd.Series([pd.NA, pd.NA], dtype="string")
    with pytest.raises(ValueError):
        accuracy_report(ref, pred, LABELS)


# ============================================================ 6. flag_within / accuracy_by_group

# Urban mask over the top half of the raster (rows 0-1), as two overlapping
# boxes, so points in the overlap would be duplicated by a naive sjoin.
URBAN = gpd.GeoDataFrame(
    {"name": ["west", "east"]},
    geometry=[box(X0, Y0 - 40, X0 + 50, Y0), box(X0 + 30, Y0 - 40, X0 + 80, Y0)],
    crs=UTM,
)
URBAN_IDS = {"p1", "p2", "p3", "p4", "p10"}


def test_flag_within_overlapping_polygons():
    pts = points_utm()
    out = flag_within(pts, URBAN)
    assert out.name == "within" and out.dtype == bool
    assert out.index.equals(pts.index)  # one value per point, no duplicates
    assert set(out[out].index) == URBAN_IDS


def test_flag_within_boundary_counts_as_inside():
    pts = xy_points([(X0 + 10, Y0 - 40)])  # exactly on the mask's bottom edge
    assert flag_within(pts, URBAN).tolist() == [True]


def test_flag_within_crs_mismatch_raises():
    with pytest.raises(CRSMismatchError):
        flag_within(points_utm().to_crs(4326), URBAN)


def groups():
    pts = points_utm()
    return flag_within(pts, URBAN).map({True: "urban", False: "wildland"})


def test_groups_sum_to_overall():
    ref, pred = agreement_inputs()
    overall = accuracy_report(ref, pred, LABELS)
    by = accuracy_by_group(ref, pred, groups(), LABELS)
    assert list(by) == ["urban", "wildland"]
    total = sum(r.matrix for r in by.values())
    pd.testing.assert_frame_equal(total, overall.matrix)
    for field in ("n_measurable", "n_unmeasurable", "n_excluded"):
        assert sum(getattr(r, field) for r in by.values()) == getattr(overall, field)


def test_groups_hand_computed_urban():
    rep = accuracy_by_group(*agreement_inputs(), groups(), LABELS)["urban"]
    # urban measurable: p1 none/none, p2 none/low, p3 low/low, p4 high/low
    assert rep.n_measurable == 4 and rep.n_excluded == 1
    assert rep.overall == pytest.approx(2 / 4)


def test_groups_missing_group_raises():
    ref, pred = agreement_inputs()
    g = groups().copy()
    g.iloc[0] = None
    with pytest.raises(ValueError):
        accuracy_by_group(ref, pred, g, LABELS)


def test_groups_skip_group_without_measurable_points():
    ref, pred = agreement_inputs()
    g = groups().copy()
    g[["p7", "p8"]] = "ocean"  # only unmeasurable points
    by = accuracy_by_group(ref, pred, g, LABELS)
    assert "ocean" not in by


# ============================================================ 7. export

def test_fact_table_shape_and_schema():
    rep = accuracy_report(*agreement_inputs(), LABELS)
    fact = to_fact_confusion(rep, fire_id="synthetic", reference_source="dins")
    assert tuple(fact.columns) == FACT_CONFUSION_COLUMNS
    assert len(fact) == len(LABELS) ** 2
    assert fact["count"].dtype == np.int64
    assert fact["count"].sum() == rep.n_measurable
    assert (fact["group"] == "all").all()
    for col in FACT_CONFUSION_COLUMNS[:-1]:
        assert fact[col].dtype == object
    first = fact.iloc[1]
    assert (first["reference_class"], first["predicted_class"], first["count"]) == ("none", "low", 1)


def test_fact_tables_concatenate_and_roundtrip(tmp_path):
    ref, pred = agreement_inputs()
    parts = [to_fact_confusion(accuracy_report(ref, pred, LABELS), fire_id="synthetic", reference_source="dins")]
    for name, rep in accuracy_by_group(ref, pred, groups(), LABELS).items():
        parts.append(to_fact_confusion(rep, fire_id="synthetic", reference_source="dins", group=name))
    fact = pd.concat(parts, ignore_index=True)
    path = write_parquet(fact, tmp_path / "tables" / "fact_confusion.parquet")
    back = pd.read_parquet(path)
    assert list(back.columns) == list(FACT_CONFUSION_COLUMNS)  # no index column
    assert len(back) == 3 * len(LABELS) ** 2
    assert back["count"].dtype == np.int64
    assert back.groupby("group")["count"].sum().to_dict() == {"all": 7, "urban": 4, "wildland": 3}


# ============================================================ real fixture (once you save it)

DINS_FIXTURE = REPO / "tests" / "fixtures" / "validate" / "palisades_dins_sample.geojson"


@pytest.mark.skipif(not DINS_FIXTURE.exists(), reason="run scripts/save_reference_fixture.py first")
def test_real_dins_fixture_is_fully_crosswalked():
    cw = load_crosswalk(REPO / "configs" / "crosswalk_dins.toml")
    gdf = load_reference(DINS_FIXTURE, "DAMAGE")
    assert 20 <= len(gdf) <= 200  # "a few dozen": small enough to commit
    labels = apply_crosswalk(gdf["DAMAGE"], cw.reference, missing=cw.skip)
    assert labels.notna().any()


# ============================================================ regression gates (review, Dec 21)

def test_groups_do_not_swallow_real_errors():
    """Only 'zero measurable points' may skip a group. A bad label in one
    group must raise, not silently drop that group (the groups would then
    no longer sum to the overall matrix)."""
    ref = pd.Series(["none", "low", "typo"], dtype="string")
    pred = pd.Series(["none", "low", "low"], dtype="string")
    g = pd.Series(["a", "a", "b"])
    with pytest.raises(ValueError, match="typo"):
        accuracy_by_group(ref, pred, g, LABELS)


def test_sample_rejects_transposed_raster():
    """(x, y) order is 2-D and integer but samples the wrong pixel."""
    with pytest.raises(TypeError):
        sample_classes(points_utm(), class_raster().transpose("x", "y"))


# ============================================================ 8. open_classes (live run)

def write_class_tif(path, arr=CLASSES4, crs=UTM, nodata=NODATA_CLASS, count=1):
    import rasterio

    profile = dict(
        driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=count,
        dtype=str(arr.dtype), transform=Affine(RES, 0, X0, 0, -RES, Y0),
    )
    if crs is not None:
        profile["crs"] = crs
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.open(path, "w", **profile) as dst:
        for b in range(1, count + 1):
            dst.write(arr, b)
    return path


def test_open_classes_roundtrip(tmp_path):
    da = open_classes(write_class_tif(tmp_path / "severity.tif"))
    assert da.dims == ("y", "x") and da.dtype == np.uint8
    assert da.odc.geobox == class_raster().odc.geobox
    np.testing.assert_array_equal(da.values, CLASSES4)  # 255 stays 255


def test_open_classes_feeds_sample_classes(tmp_path):
    """The live path gives the same answer as the in-memory raster."""
    da = open_classes(write_class_tif(tmp_path / "severity.tif"))
    pd.testing.assert_series_equal(
        sample_classes(points_utm(), da), sample_classes(points_utm(), class_raster())
    )


def test_open_classes_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.tif"):
        open_classes(tmp_path / "nope.tif")


def test_open_classes_no_crs(tmp_path):
    with pytest.raises(CRSMismatchError):
        open_classes(write_class_tif(tmp_path / "s.tif", crs=None))


@pytest.mark.parametrize("nodata", [None, 0], ids=["unset", "zero"])
def test_open_classes_wrong_nodata(tmp_path, nodata):
    with pytest.raises(ValueError):
        open_classes(write_class_tif(tmp_path / "s.tif", nodata=nodata))


def test_open_classes_rejects_float(tmp_path):
    path = write_class_tif(tmp_path / "dnbr.tif", arr=CLASSES4.astype("float32"), nodata=255.0)
    with pytest.raises(TypeError):
        open_classes(path)


def test_open_classes_rejects_multiband(tmp_path):
    with pytest.raises(ValueError):
        open_classes(write_class_tif(tmp_path / "s.tif", count=2))


# ============================================================ 9. select_incident

# Perimeter: the left half of the raster (cols 0-1), handed over in EPSG:4326
# like the real perimeter file.
PERIM = gpd.GeoDataFrame(geometry=[box(X0, Y0 - 80, X0 + 40, Y0)], crs=UTM).to_crs(4326)


def dins_like():
    """Four points, every combination of (right name?) x (inside perimeter?),
    in a third CRS (California Albers, like the real download)."""
    gdf = gpd.GeoDataFrame(
        {
            INCIDENT_COL: ["Palisades", "Palisades", "Woolsey", "Woolsey"],
            "DAMAGE": ["Destroyed", "Minor", "Destroyed", "No Damage"],
        },
        geometry=[
            Point(*centre(1, 0)),  # Palisades, inside   -> kept
            Point(*centre(1, 3)),  # Palisades, outside  -> dropped (geocode error)
            Point(*centre(2, 1)),  # Woolsey, inside     -> dropped (earlier fire)
            Point(*centre(0, 3)),  # Woolsey, outside    -> dropped
        ],
        index=pd.Index([10, 11, 12, 13], name="fid"),
        crs=UTM,
    )
    return gdf.to_crs(6414)


def test_select_incident_needs_both_filters():
    pts = dins_like()
    out = select_incident(pts, PERIM, name="Palisades")
    assert out.index.tolist() == [10]
    assert out.crs == pts.crs  # still in the points' CRS
    assert out.geom_equals(pts.loc[[10]]).all()


def test_select_incident_boundary_counts_as_inside():
    pts = gpd.GeoDataFrame(
        {INCIDENT_COL: ["Palisades"]}, geometry=[Point(X0 + 40, Y0 - 30)], crs=UTM
    )  # exactly on the perimeter's east edge
    perim_utm = PERIM.to_crs(UTM)
    assert len(select_incident(pts, perim_utm, name="Palisades")) == 1


def test_select_incident_does_not_touch_inputs():
    pts, perim = dins_like(), PERIM.copy()
    before = pts.copy()
    select_incident(pts, perim, name="Palisades")
    assert pts.crs == before.crs and pts.equals(before)
    assert perim.crs.to_epsg() == 4326


def test_select_incident_no_match_raises():
    with pytest.raises(ValueError, match="palisades"):
        select_incident(dins_like(), PERIM, name="palisades")  # wrong case


def test_select_incident_missing_column():
    with pytest.raises(ValueError, match="FIRE_NAME"):
        select_incident(dins_like(), PERIM, name="Palisades", name_col="FIRE_NAME")


def test_select_incident_requires_crs():
    no_crs = PERIM.set_crs(None, allow_override=True)
    with pytest.raises(CRSMismatchError):
        select_incident(dins_like(), no_crs, name="Palisades")


# ============================================================ 10. validate_points / 11. fact_table

def test_validate_points_reproduces_hand_matrix():
    reports = validate_points(points_utm().to_crs(4326), class_raster(), TEST_CROSSWALK, label_col="DAMAGE")
    assert list(reports) == ["all"]
    rep = reports["all"]
    pd.testing.assert_frame_equal(rep.matrix, EXPECTED_MATRIX)
    assert (rep.n_measurable, rep.n_unmeasurable, rep.n_excluded) == (7, 2, 1)


def test_validate_points_with_groups():
    reports = validate_points(points_utm(), class_raster(), TEST_CROSSWALK, label_col="DAMAGE", groups=groups())
    assert list(reports) == ["all", "urban", "wildland"]
    pd.testing.assert_frame_equal(reports["urban"].matrix + reports["wildland"].matrix, reports["all"].matrix)


def test_validate_points_group_named_all_raises():
    g = groups().replace({"urban": "all"})
    with pytest.raises(ValueError):
        validate_points(points_utm(), class_raster(), TEST_CROSSWALK, label_col="DAMAGE", groups=g)


def test_fact_table_combines_reports(tmp_path):
    reports = validate_points(points_utm(), class_raster(), TEST_CROSSWALK, label_col="DAMAGE", groups=groups())
    fact = fact_table(reports, fire_id="synthetic", reference_source="dins")
    assert tuple(fact.columns) == FACT_CONFUSION_COLUMNS
    assert fact.index.equals(pd.RangeIndex(len(fact)))
    assert len(fact) == 3 * len(LABELS) ** 2
    assert fact.groupby("group", sort=False)["count"].sum().to_dict() == {"all": 7, "urban": 4, "wildland": 3}
    back = pd.read_parquet(write_parquet(fact, tmp_path / "fact_confusion.parquet"))
    # pandas 3 reads Parquet text back as its str dtype, not object: compare values
    pd.testing.assert_frame_equal(back, fact, check_dtype=False)
    assert back["count"].dtype == np.int64


def test_fact_table_empty_raises():
    with pytest.raises(ValueError):
        fact_table({}, fire_id="x", reference_source="dins")


# ============================================================ 12. clip_to_perimeter

# A triangular perimeter (right angle at the origin, legs 300 m) and four
# 50 m "census blocks", built in UTM metres, then stored the way SILVIS
# stores them (EPSG:5070 Albers shapefile) while the perimeter arrives in
# EPSG:4326, like data/palisades_perimeter.geojson.
#
#      300 +\
#          |  \      C (230..280): inside the triangle's bounding box,
#          |    \        but past the hypotenuse -> dropped
#          |  B   \  B (120..200): straddles the hypotenuse -> kept WHOLE
#          |        \
#          | A        \  A (20..70): fully inside -> kept
#        0 +-----------+ 300          D: 1 km away, outside the bbox -> dropped
from shapely.geometry import Polygon  # noqa: E402

WUI_CRS = 5070
TRI = gpd.GeoDataFrame(
    geometry=[Polygon([(X0, Y0 - 300), (X0 + 300, Y0 - 300), (X0, Y0)])], crs=UTM
)
BLOCKS = {
    "A": (20, 20, 70, 70),
    "B": (120, 120, 200, 200),
    "C": (230, 230, 280, 280),
    "D": (1000, 1000, 1050, 1050),
}


def block_geom(x0, y0, x1, y1):
    # offsets are measured from the triangle's right-angle corner (X0, Y0-300)
    return box(X0 + x0, Y0 - 300 + y0, X0 + x1, Y0 - 300 + y1)


@pytest.fixture
def wui_file(tmp_path):
    gdf = gpd.GeoDataFrame(
        {
            "BLK20": list(BLOCKS),
            "WUICLASS_2": ["High_Dens_Interface", "Med_Dens_Intermix", "Uninhabited_Veg", "Water"],
            "HU2020": [120, 40, 0, 0],
        },
        geometry=[block_geom(*b) for b in BLOCKS.values()],
        crs=UTM,
    ).to_crs(WUI_CRS)
    path = tmp_path / "wui.shp"
    gdf.to_file(path)
    return path


def perimeter_4326():
    return TRI.to_crs(4326)


def clip(path, **kw):
    kw.setdefault("columns", ["BLK20", "WUICLASS_2"])
    return clip_to_perimeter(path, perimeter_4326(), **kw)


def test_clip_keeps_touching_blocks_whole(wui_file):
    out = clip(wui_file)
    assert sorted(out["BLK20"]) == ["A", "B"]  # C is in the bbox but not the triangle
    src = gpd.read_file(wui_file).set_index("BLK20")
    for blk in ("A", "B"):
        got = out.set_index("BLK20").geometry[blk]
        assert got.area == pytest.approx(src.geometry[blk].area)  # B not cut at the hypotenuse
        assert got.equals_exact(src.geometry[blk], tolerance=1e-6)


def test_clip_returns_file_crs_and_clean_index(wui_file):
    out = clip(wui_file)
    assert out.crs.to_epsg() == WUI_CRS  # the file's CRS, not the perimeter's
    assert out.index.equals(pd.RangeIndex(len(out)))


def test_clip_columns_and_rename(wui_file):
    out = clip(wui_file, rename={"WUICLASS_2": "wui_class_2020"})
    assert list(out.columns) == ["BLK20", "wui_class_2020", "geometry"]  # HU2020 not read
    assert set(out["wui_class_2020"]) == {"High_Dens_Interface", "Med_Dens_Intermix"}


def test_clip_unknown_column_raises(wui_file):
    with pytest.raises(ValueError, match="WUICLASS_3"):
        clip(wui_file, columns=["BLK20", "WUICLASS_3"])


def test_clip_rename_key_must_be_a_column(wui_file):
    with pytest.raises(ValueError, match="HU2020"):
        clip(wui_file, rename={"HU2020": "housing"})


def test_clip_reads_with_bbox_in_file_crs(wui_file, monkeypatch):
    """Gate: the file is read through a bbox, in the file's own units (metres
    in EPSG:5070), not the perimeter's degrees."""
    calls = []
    real = gpd.read_file

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(gpd, "read_file", spy)
    clip(wui_file)
    boxed = [c["bbox"] for c in calls if c.get("bbox") is not None]
    assert boxed, "read the features with gpd.read_file(..., bbox=...)"
    tri_5070 = TRI.to_crs(WUI_CRS).total_bounds
    np.testing.assert_allclose(boxed[-1], tri_5070, atol=1.0)
    assert any(c.get("columns") for c in calls if c.get("bbox") is not None), "pass columns= too"


def test_clip_no_overlap_raises(wui_file):
    far = gpd.GeoDataFrame(geometry=[box(-120.0, 37.0, -119.99, 37.01)], crs=4326)
    with pytest.raises(ValueError):
        clip_to_perimeter(wui_file, far, columns=["BLK20"])


def test_clip_bbox_hit_but_nothing_touches_raises(wui_file):
    # a sliver just past C's corner: inside C's bbox overlap region, touching no block
    tiny = gpd.GeoDataFrame(geometry=[block_geom(285, 285, 290, 290)], crs=UTM).to_crs(4326)
    with pytest.raises(ValueError):
        clip_to_perimeter(wui_file, tiny, columns=["BLK20"])


def test_clip_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.shp"):
        clip_to_perimeter(tmp_path / "nope.shp", perimeter_4326(), columns=["BLK20"])


def test_clip_file_without_crs(wui_file):
    wui_file.with_suffix(".prj").unlink()
    with pytest.raises(CRSMismatchError):
        clip(wui_file)


def test_clip_perimeter_without_crs(wui_file):
    bad = perimeter_4326().set_crs(None, allow_override=True)
    with pytest.raises(CRSMismatchError):
        clip_to_perimeter(wui_file, bad, columns=["BLK20"])


def test_clip_does_not_touch_perimeter(wui_file):
    per = perimeter_4326()
    before = per.copy()
    clip_to_perimeter(wui_file, per, columns=["BLK20"])
    assert per.crs.to_epsg() == 4326 and per.geom_equals(before).all()

