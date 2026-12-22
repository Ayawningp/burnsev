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
    apply_crosswalk,
    confusion,
    flag_within,
    load_crosswalk,
    load_reference,
    sample_classes,
    to_fact_confusion,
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
