"""Phase 4 test gates: measuring burn severity (offline).

Two kinds of input, as in test_clean.py:
* tiny hand-built DataArrays on an odc-geo grid (``band`` helper), for the
  single-function gates;
* Phase 2's ``synthetic_scene`` run through load_bands -> clean_pair, for the
  end-to-end gates. Its reflectance is pre nir/swir = 0.2/0.05 and post
  0.05/0.2, so NBR_pre = 0.6, NBR_post = -0.6 and dNBR = 1.2 (high severity)
  on every clear pixel, with about half the pixels masked by the SCL
  checkerboard.

The network is blocked for every test in this file.
"""
import socket
import warnings

import dask.array as da
import geopandas as gpd
import numpy as np
import pytest
import xarray as xr
from affine import Affine
from odc.geo.geobox import GeoBox
from odc.geo.xr import wrap_xr
from shapely.geometry import Point, Polygon, box

from burnsev.clean import clean_pair
from burnsev.crs import CRSMismatchError
from burnsev.load import load_bands
from burnsev.severity import (
    CLASS_NAMES,
    EFFIS_THRESHOLDS,
    NODATA_CLASS,
    AreaReport,
    class_areas,
    classify,
    dnbr,
    nbr,
    perimeter_mask,
)

SO = {"nir08": (0.0001, -0.1), "swir22": (0.0001, -0.1)}
ORIGIN = (360000.0, 3770400.0)  # top-left corner, on the 20 m grid
UTM = "EPSG:32611"
F32 = np.float32
nan = np.nan


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise RuntimeError("network access attempted in an offline test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def grid(shape, rx=20, ry=None, crs=UTM, origin=ORIGIN):
    """North-up GeoBox; ry defaults to rx (pass ry for non-square pixels)."""
    ry = rx if ry is None else ry
    return GeoBox(shape, Affine(rx, 0, origin[0], 0, -ry, origin[1]), crs)


def band(arr, rx=20, ry=None, crs=UTM, origin=ORIGIN, chunk=2):
    """Wrap a 2-D numpy array as a lazy DataArray on a north-up grid."""
    g = grid(np.shape(arr), rx, ry, crs, origin)
    out = wrap_xr(np.asarray(arr), g)  # dims are (latitude, longitude) for EPSG:4326
    return out.chunk({d: chunk for d in out.dims})


def ha(n_pixels, pixel_m2=400.0):
    return n_pixels * pixel_m2 / 1e4


# 3x3 hand-computed case. NBR = (n - s) / (n + s):
#   pre row 0: 0.2/0.4 = 0.5 | 0/0.4 = 0 | -0.2/0.4 = -0.5
#   pre row 1: 0.2/0.3 = 2/3 | 0/0 -> NaN | NaN swir -> NaN
#   pre row 2: NaN nir -> NaN | -0.1/0.2 = -0.5 | 0/0.3 = 0
PRE_N = np.array([[0.30, 0.20, 0.10], [0.25, 0.00, 0.20], [nan, 0.05, 0.15]], F32)
PRE_S = np.array([[0.10, 0.20, 0.30], [0.05, 0.00, nan], [0.40, 0.15, 0.15]], F32)
PRE_NBR = np.array([[0.5, 0.0, -0.5], [2 / 3, nan, nan], [nan, -0.5, 0.0]])

POST_N = np.array([[0.10, 0.20, 0.15], [0.05, 0.30, 0.20], [0.20, 0.05, 0.20]], F32)
POST_S = np.array([[0.30, 0.10, 0.15], [0.25, 0.10, 0.20], [0.20, 0.25, 0.10]], F32)
POST_NBR = np.array([[-0.5, 1 / 3, 0.0], [-2 / 3, 0.5, 0.0], [0.0, -2 / 3, 1 / 3]])

DNBR = PRE_NBR - POST_NBR  # 1, -1/3, -1/2 | 4/3, NaN, NaN | NaN, 1/6, -1/3


def pair(n, s):
    return xr.Dataset({"nir08": band(n), "swir22": band(s)})


# ====================================================== 1. nbr

def test_nbr_matches_hand_computation():
    out = nbr(band(PRE_N), band(PRE_S)).values
    np.testing.assert_allclose(out, PRE_NBR, atol=1e-6, equal_nan=True)
    out = nbr(band(POST_N), band(POST_S)).values
    np.testing.assert_allclose(out, POST_NBR, atol=1e-6, equal_nan=True)


def test_nbr_nan_in_either_input_gives_nan():
    out = nbr(band(PRE_N), band(PRE_S)).values
    assert np.isnan(out[1, 2])  # NaN swir
    assert np.isnan(out[2, 0])  # NaN nir


def test_nbr_zero_denominator_is_nan_without_warning():
    # 0 + 0 and -0.02 + 0.02: reflectance can go negative after the offset.
    n = np.array([[0.0, -0.02], [0.3, 0.1]], F32)
    s = np.array([[0.0, 0.02], [0.1, 0.1]], F32)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out = nbr(band(n), band(s)).values
    assert np.isnan(out[0, 0]) and np.isnan(out[0, 1])
    assert not np.isinf(out).any()
    np.testing.assert_allclose(out[1], [0.5, 0.0], atol=1e-6)


def test_nbr_is_float32_lazy_and_on_input_grid():
    n = band(PRE_N)
    out = nbr(n, band(PRE_S))
    assert out.dtype == np.float32
    assert isinstance(out.data, da.Array)
    assert out.odc.geobox == n.odc.geobox


def test_nbr_refuses_raw_digital_numbers():
    dn = np.array([[3000, 1500]], dtype="uint16")
    with pytest.raises(TypeError):
        nbr(band(dn), band(dn))


def test_nbr_refuses_mismatched_grids():
    shifted = band(PRE_S, origin=(ORIGIN[0] + 20, ORIGIN[1]))  # one pixel east
    with pytest.raises(ValueError):
        nbr(band(PRE_N), shifted)


# ====================================================== 2. dnbr

def test_dnbr_matches_hand_computation():
    out = dnbr(pair(PRE_N, PRE_S), pair(POST_N, POST_S)).values
    np.testing.assert_allclose(out, DNBR, atol=1e-6, equal_nan=True)


def test_dnbr_sign_burn_is_positive():
    # Burned: NIR down, SWIR up. Regrowth: the reverse.
    burn = dnbr(pair([[0.3]], [[0.1]]), pair([[0.1]], [[0.3]])).values
    regrow = dnbr(pair([[0.1]], [[0.3]]), pair([[0.3]], [[0.1]])).values
    assert burn[0, 0] > 0 > regrow[0, 0]


def test_dnbr_nan_where_either_date_nan():
    out = dnbr(pair(PRE_N, PRE_S), pair(POST_N, POST_S)).values
    assert np.isnan(out[1, 1]) and np.isnan(out[1, 2]) and np.isnan(out[2, 0])
    assert np.isfinite(out[~np.isnan(DNBR)]).all()


def test_dnbr_is_2d_float32_lazy_on_grid():
    pre = pair(PRE_N, PRE_S)
    out = dnbr(pre, pair(POST_N, POST_S))
    assert out.dims == ("y", "x")
    assert out.dtype == np.float32
    assert isinstance(out.data, da.Array)
    assert out.odc.geobox == pre.odc.geobox


@pytest.mark.parametrize("missing", ["nir08", "swir22"])
def test_dnbr_missing_band_raises_naming_it(missing):
    pre = pair(PRE_N, PRE_S).drop_vars(missing)
    with pytest.raises(ValueError, match=missing):
        dnbr(pre, pair(POST_N, POST_S))


def test_dnbr_mismatched_grids_raise():
    post = pair(POST_N, POST_S)
    shifted = post.assign_coords(x=post.x + 20)
    with pytest.raises(ValueError):
        dnbr(pair(PRE_N, PRE_S), shifted)


# ====================================================== 3. classify

BOUNDARIES = [
    (-0.5, 0), (0.099, 0),
    (0.100, 1), (0.269, 1),
    (0.270, 2), (0.439, 2),
    (0.440, 3), (0.659, 3),
    (0.660, 4), (1.5, 4),
]


def test_effis_constants_agree():
    assert EFFIS_THRESHOLDS == (0.100, 0.270, 0.440, 0.660)
    assert len(CLASS_NAMES) == len(EFFIS_THRESHOLDS) + 1
    assert NODATA_CLASS == 255


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("value, expected", BOUNDARIES)
def test_every_boundary_lands_in_documented_class(value, expected, dtype):
    out = classify(band(np.array([[value]], dtype=dtype), chunk=1)).values
    assert out[0, 0] == expected


@pytest.mark.parametrize("value, expected", BOUNDARIES)
def test_float32_compared_in_its_own_dtype(value, expected):
    # float32(0.44) is 0.43999999761...; against a float64 threshold of 0.44
    # it lands one class low. np.digitize with float64 bins does exactly this.
    thresholds = np.array(EFFIS_THRESHOLDS, dtype="float64")
    out = classify(band(np.array([[value]], dtype=F32), chunk=1), thresholds).values
    assert out[0, 0] == expected


def test_classify_nan_becomes_nodata_class():
    out = classify(band(np.array([[nan, 0.5]], F32))).values
    assert out[0, 0] == NODATA_CLASS and out[0, 1] == 3


def test_classify_is_uint8_lazy_on_grid():
    d = band(np.array([[0.0, 0.3], [nan, 0.9]], F32))
    out = classify(d)
    assert out.dtype == np.uint8
    assert isinstance(out.data, da.Array)
    assert out.odc.geobox == d.odc.geobox


def test_classify_uses_the_thresholds_passed_in():
    d = band(np.array([[-0.1, 0.0, 0.5, 1.0]], F32))
    out = classify(d, thresholds=(0.0, 1.0)).values
    np.testing.assert_array_equal(out, [[0, 1, 1, 2]])


@pytest.mark.parametrize(
    "thresholds",
    [(), (0.27, 0.10), (0.1, 0.1), (0.1, nan), (0.1, np.inf), tuple(np.linspace(0, 1, 255))],
    ids=["empty", "decreasing", "duplicate", "nan", "inf", "too_many"],
)
def test_bad_thresholds_raise(thresholds):
    with pytest.raises(ValueError):
        classify(band(np.zeros((2, 2), F32)), thresholds)


def test_classify_refuses_integer_input():
    with pytest.raises(TypeError):
        classify(band(np.zeros((2, 2), "int16")))


# ====================================================== 4. perimeter_mask

def gs(*geoms, crs=UTM):
    return gpd.GeoSeries(list(geoms), crs=crs)


def test_mask_on_like_grid_and_bool():
    like = band(np.zeros((10, 10), F32))
    poly = box(ORIGIN[0], ORIGIN[1] - 200, ORIGIN[0] + 200, ORIGIN[1])
    m = perimeter_mask(gs(poly), like)
    assert m.dtype == bool
    assert m.dims == ("y", "x")
    assert m.odc.geobox == like.odc.geobox


def test_mask_accepts_a_dataset_as_like():
    like = pair(PRE_N, PRE_S)
    poly = box(ORIGIN[0], ORIGIN[1] - 60, ORIGIN[0] + 60, ORIGIN[1])
    m = perimeter_mask(gpd.GeoDataFrame(geometry=gs(poly)), like)
    assert m.values.all()


def test_mask_grid_aligned_box_is_exact():
    like = band(np.zeros((10, 10), F32))
    # columns 2..4, rows 1..2
    poly = box(ORIGIN[0] + 40, ORIGIN[1] - 60, ORIGIN[0] + 100, ORIGIN[1] - 20)
    expected = np.zeros((10, 10), bool)
    expected[1:3, 2:5] = True
    np.testing.assert_array_equal(perimeter_mask(gs(poly), like).values, expected)


def test_mask_follows_like_transform_not_just_crs():
    # Same polygon, grid shifted one pixel east: the mask shifts one column west.
    poly = box(ORIGIN[0] + 40, ORIGIN[1] - 60, ORIGIN[0] + 100, ORIGIN[1] - 20)
    shifted = band(np.zeros((10, 10), F32), origin=(ORIGIN[0] + 20, ORIGIN[1]))
    expected = np.zeros((10, 10), bool)
    expected[1:3, 1:4] = True
    np.testing.assert_array_equal(perimeter_mask(gs(poly), shifted).values, expected)


def test_mask_uses_pixel_centre_rule():
    # x 15..45 m: only column 1's centre (30 m) is inside. all_touched would
    # also take columns 0 and 2.
    like = band(np.zeros((4, 4), F32))
    poly = box(ORIGIN[0] + 15, ORIGIN[1] - 80, ORIGIN[0] + 45, ORIGIN[1])
    m = perimeter_mask(gs(poly), like).values
    assert m[:, 1].all()
    assert not m[:, [0, 2, 3]].any()


def test_mask_excludes_holes():
    like = band(np.zeros((10, 10), F32))
    x0, y0 = ORIGIN
    outer = [(x0, y0), (x0 + 200, y0), (x0 + 200, y0 - 200), (x0, y0 - 200)]
    hole = [(x0 + 60, y0 - 60), (x0 + 140, y0 - 60), (x0 + 140, y0 - 140), (x0 + 60, y0 - 140)]
    m = perimeter_mask(gs(Polygon(outer, [hole])), like).values
    assert m.sum() == 100 - 16
    assert not m[3:7, 3:7].any()


def test_mask_unions_several_polygons():
    like = band(np.zeros((10, 10), F32))
    a = box(ORIGIN[0], ORIGIN[1] - 20, ORIGIN[0] + 20, ORIGIN[1])            # pixel (0, 0)
    b = box(ORIGIN[0] + 180, ORIGIN[1] - 200, ORIGIN[0] + 200, ORIGIN[1] - 180)  # pixel (9, 9)
    m = perimeter_mask(gs(a, b), like).values
    assert m.sum() == 2 and m[0, 0] and m[9, 9]


def test_mask_refuses_wrong_crs():
    like = band(np.zeros((10, 10), F32))
    poly_utm = gs(box(ORIGIN[0], ORIGIN[1] - 200, ORIGIN[0] + 200, ORIGIN[1]))
    with pytest.raises(CRSMismatchError):
        perimeter_mask(poly_utm.to_crs(4326), like)


def test_mask_refuses_empty_perimeter():
    with pytest.raises(ValueError):
        perimeter_mask(gpd.GeoSeries([], crs=UTM), band(np.zeros((4, 4), F32)))


def test_raster_area_matches_vector_area():
    # Roadmap gate: within one pixel of error per boundary pixel.
    res = 20
    like = band(np.zeros((40, 40), F32), rx=res)
    circle = Point(ORIGIN[0] + 401.0, ORIGIN[1] - 397.0).buffer(300)  # off-grid centre
    m = perimeter_mask(gs(circle), like).values
    raster_m2 = m.sum() * res * res
    tolerance = (circle.length / res) * res * res
    assert abs(raster_m2 - circle.area) <= tolerance


# ====================================================== 5. class_areas

@pytest.fixture
def small():
    """4x5 classes on a 20 m grid; perimeter covers the left 4 columns."""
    classes = np.array(
        [
            [0, 1, 2, 3, 4],
            [4, 4, 255, 255, 4],
            [1, 1, 4, 255, 4],
            [0, 0, 0, 0, 4],
        ],
        dtype="uint8",
    )
    perim = np.zeros((4, 5), bool)
    perim[:, :4] = True
    return band(classes), band(perim)


def test_class_areas_known_counts(small):
    r = class_areas(*small)
    assert isinstance(r, AreaReport)
    # inside: class 0 x5, 1 x3, 2 x1, 3 x1, 4 x3, nodata x3 (column 4 ignored)
    expected = {0: ha(5), 1: ha(3), 2: ha(1), 3: ha(1), 4: ha(3)}
    assert r.hectares == pytest.approx(expected)
    assert r.masked_ha == pytest.approx(ha(3))
    assert r.perimeter_ha == pytest.approx(ha(16))
    assert r.masked_fraction == pytest.approx(3 / 16)


def test_class_areas_sum_to_perimeter(small):
    r = class_areas(*small)
    assert sum(r.hectares.values()) + r.masked_ha == pytest.approx(r.perimeter_ha)


def test_class_areas_plain_types_and_every_class_listed():
    classes = band(np.full((2, 2), 4, "uint8"))
    r = class_areas(classes, band(np.ones((2, 2), bool)))
    assert list(r.hectares) == [0, 1, 2, 3, 4]
    assert r.hectares[0] == 0.0
    for k, v in r.hectares.items():
        assert type(k) is int and type(v) is float
    for v in (r.masked_ha, r.perimeter_ha, r.masked_fraction):
        assert type(v) is float


def test_class_areas_non_square_pixels():
    # 20 m x 30 m = 600 m^2 = 0.06 ha. Squaring the x size would give 0.04.
    classes = band(np.full((2, 3), 2, "uint8"), rx=20, ry=30)
    perim = band(np.ones((2, 3), bool), rx=20, ry=30)
    assert class_areas(classes, perim).hectares[2] == pytest.approx(6 * 0.06)


def test_class_areas_custom_n_classes():
    classes = band(np.array([[0, 1], [2, 2]], "uint8"))
    r = class_areas(classes, band(np.ones((2, 2), bool)), n_classes=3)
    assert r.hectares == pytest.approx({0: ha(1), 1: ha(1), 2: ha(2)})


def test_class_areas_unexpected_class_raises():
    classes = band(np.array([[0, 7], [1, 1]], "uint8"))  # 7 is no class
    with pytest.raises(ValueError):
        class_areas(classes, band(np.ones((2, 2), bool)))


def test_class_areas_refuses_float_classes():
    with pytest.raises(TypeError):
        class_areas(band(np.zeros((2, 2), F32)), band(np.ones((2, 2), bool)))


def test_class_areas_refuses_mismatched_grids(small):
    classes, perim = small
    with pytest.raises(ValueError):
        class_areas(classes, perim.assign_coords(x=perim.x + 20))


def test_class_areas_refuses_geographic_crs():
    classes = band(np.zeros((2, 2), "uint8"), rx=0.0002, crs="EPSG:4326", origin=(-118.5, 34.1))
    perim = band(np.ones((2, 2), bool), rx=0.0002, crs="EPSG:4326", origin=(-118.5, 34.1))
    with pytest.raises(ValueError):
        class_areas(classes, perim)


def test_class_areas_refuses_empty_perimeter(small):
    classes, _ = small
    with pytest.raises(ValueError):
        class_areas(classes, band(np.zeros((4, 5), bool)))


# ====================================================== 6. end to end

@pytest.fixture(scope="module")
def run(synthetic_scene):
    ds = load_bands(synthetic_scene["items"], synthetic_scene["aoi"])
    cp = clean_pair(ds.isel(time=0), ds.isel(time=1), SO)
    d = dnbr(cp.pre, cp.post)
    classes = classify(d)
    perim = perimeter_mask(synthetic_scene["aoi_utm"], classes)
    return {
        "valid": cp.valid.values, "dnbr": d, "classes": classes, "perim": perim,
        "report": class_areas(classes, perim), "aoi_utm": synthetic_scene["aoi_utm"],
    }


def test_e2e_dnbr_value_on_clear_pixels(run):
    d = run["dnbr"].values
    np.testing.assert_allclose(d[run["valid"]], 1.2, atol=1e-5)
    assert np.isnan(d[~run["valid"]]).all()


def test_e2e_everything_up_to_classes_stays_lazy(run):
    assert isinstance(run["dnbr"].data, da.Array)
    assert isinstance(run["classes"].data, da.Array)


def test_e2e_classes(run):
    c = run["classes"].values
    assert (c[run["valid"]] == 4).all()
    assert (c[~run["valid"]] == NODATA_CLASS).all()


def test_e2e_area_table(run):
    r, v, p = run["report"], run["valid"], run["perim"].values
    assert r.hectares[4] == pytest.approx(ha((v & p).sum()))
    assert all(r.hectares[k] == 0.0 for k in range(4))
    assert r.masked_ha == pytest.approx(ha((~v & p).sum()))
    assert 0.4 < r.masked_fraction < 0.6  # checkerboard: about half unmeasurable


def test_e2e_perimeter_area_matches_vector(run):
    geom = run["aoi_utm"].iloc[0]
    tolerance_ha = (geom.length / 20) * 400 / 1e4
    assert abs(run["report"].perimeter_ha - geom.area / 1e4) <= tolerance_ha
