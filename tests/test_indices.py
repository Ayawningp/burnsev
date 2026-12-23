"""Phase 8 test gates, part 1: relative indices and the unburned offset (offline).

Hand-computed 3 x 3 case (NBR_pre chosen so the square roots are exact):

    NBR_pre                d                    RdNBR = d/sqrt|pre|     RBR = d/(pre+1.001)
    0.25  0.64  0.04       0.5  0.4  0.1        1.0   0.5   0.5         0.5/1.251 ...
    0     -0.25 NaN        0.3  0.2  0.3        NaN   0.4   NaN         0.3/1.001 ...
    0.01  0.36  0.81       -0.1 NaN  0.0        -1.0  NaN   0.0
"""
import math
import socket
import warnings

import dask.array as da
import geopandas as gpd
import numpy as np
import pytest
from affine import Affine
from odc.geo.geobox import GeoBox
from odc.geo.xr import wrap_xr
from shapely.geometry import Polygon, box

from burnsev.crs import CRSMismatchError
from burnsev.indices import offset_dnbr, rbr, rdnbr, unburned_buffer, unburned_offset

UTM = "EPSG:32611"
ORIGIN = (360000.0, 3770400.0)
F32 = np.float32
nan = np.nan


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise RuntimeError("network access attempted in an offline test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def band(arr, origin=ORIGIN, chunk=2):
    arr = np.asarray(arr)
    out = wrap_xr(arr, GeoBox(arr.shape, Affine(20, 0, origin[0], 0, -20, origin[1]), UTM))
    return out.chunk({d: chunk for d in out.dims})


def values_no_warnings(x):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        return x.values


PRE = np.array([[0.25, 0.64, 0.04], [0.0, -0.25, nan], [0.01, 0.36, 0.81]], F32)
D = np.array([[0.5, 0.4, 0.1], [0.3, 0.2, 0.3], [-0.1, nan, 0.0]], F32)
RDNBR = np.array([[1.0, 0.5, 0.5], [nan, 0.4, nan], [-1.0, nan, 0.0]])
RBR = np.array([
    [0.5 / 1.251, 0.4 / 1.641, 0.1 / 1.041],
    [0.3 / 1.001, 0.2 / 0.751, nan],
    [-0.1 / 1.011, nan, 0.0],
])


# ====================================================== 1. rdnbr, rbr

@pytest.mark.parametrize("func, expected", [(rdnbr, RDNBR), (rbr, RBR)])
def test_index_matches_hand_computation(func, expected):
    out = values_no_warnings(func(band(PRE), band(D)))
    np.testing.assert_allclose(out, expected, atol=1e-6, equal_nan=True)


def test_rdnbr_is_nan_not_inf_near_zero_pre():
    pre = np.array([[0.0, 0.0005], [-0.0005, 0.002]], F32)
    out = values_no_warnings(rdnbr(band(pre), band(np.full((2, 2), 0.3, F32))))
    assert np.isnan(out[0, 0]) and np.isnan(out[0, 1]) and np.isnan(out[1, 0])
    assert out[1, 1] == pytest.approx(0.3 / math.sqrt(0.002), rel=1e-5)


def test_rbr_is_finite_at_zero_pre():
    out = values_no_warnings(rbr(band(np.zeros((2, 2), F32)), band(np.full((2, 2), 0.3, F32))))
    np.testing.assert_allclose(out, 0.3 / 1.001, rtol=1e-6)


def test_rbr_never_flips_sign():
    # NBR below -1.001 happens when the L2A offset makes dark pixels negative.
    pre = np.array([[-1.5, -1.001], [-1.0, 0.0]], F32)
    out = values_no_warnings(rbr(band(pre), band(np.full((2, 2), 0.3, F32))))
    assert np.isnan(out[0, 0])
    assert not np.isinf(out).any()
    assert np.nanmin(out) > 0


@pytest.mark.parametrize("func, name", [(rdnbr, "rdnbr"), (rbr, "rbr")])
def test_index_is_float32_lazy_named_and_on_grid(func, name):
    pre = band(PRE)
    out = func(pre, band(D))
    assert out.dtype == np.float32
    assert isinstance(out.data, da.Array)
    assert out.odc.geobox == pre.odc.geobox
    assert out.name == name


@pytest.mark.parametrize("func", [rdnbr, rbr])
def test_index_refuses_mismatched_grids(func):
    with pytest.raises(ValueError):
        func(band(PRE), band(D, origin=(ORIGIN[0] + 20, ORIGIN[1])))


@pytest.mark.parametrize("func", [rdnbr, rbr])
def test_index_refuses_integers(func):
    ints = band(np.ones((3, 3), "int16"))
    with pytest.raises(TypeError):
        func(ints, band(D))
    with pytest.raises(TypeError):
        func(band(PRE), ints)


# ====================================================== 2. unburned_buffer

SQUARE = box(360000, 3769000, 361000, 3770000)  # 1 km x 1 km


def gs(*geoms, crs=UTM):
    return gpd.GeoSeries(list(geoms), crs=crs)


def buffered_area(r):
    return 1e6 + 4000 * r + math.pi * r ** 2  # Steiner formula for SQUARE


def test_buffer_area_uses_outer_as_distance_not_width():
    out = unburned_buffer(gs(SQUARE), 50, 200)
    assert isinstance(out, gpd.GeoSeries) and len(out) == 1
    assert out.crs.to_epsg() == 32611
    assert out.area.sum() == pytest.approx(buffered_area(200) - buffered_area(50), rel=2e-3)


def test_buffer_does_not_overlap_perimeter_or_its_holes():
    hole = box(360400, 3769400, 360600, 3769600)
    perim = Polygon(SQUARE.exterior.coords, [list(hole.exterior.coords)])
    ring = unburned_buffer(gs(perim), 0, 150).union_all()
    assert ring.intersection(SQUARE).area == pytest.approx(0, abs=1e-6)


def test_buffer_subtracts_excluded_land():
    town = box(361000, 3768000, 363000, 3771000)  # everything to the east
    full = unburned_buffer(gs(SQUARE), 50, 200).union_all()
    out = unburned_buffer(gs(SQUARE), 50, 200, exclude=gpd.GeoDataFrame(geometry=gs(town)))
    assert len(out) == 1
    assert out.union_all().intersection(town).area == pytest.approx(0, abs=1e-6)
    assert out.area.sum() == pytest.approx(full.area - full.intersection(town).area, rel=1e-6)


def test_buffer_exclude_must_share_the_crs():
    with pytest.raises(CRSMismatchError):
        unburned_buffer(gs(SQUARE), 50, 200, exclude=gs(SQUARE).to_crs(4326))


def test_buffer_refuses_nothing_left():
    with pytest.raises(ValueError):
        unburned_buffer(gs(SQUARE), 50, 200, exclude=gs(SQUARE.buffer(1000)))


@pytest.mark.parametrize("inner, outer", [(200, 200), (300, 200), (-1, 200)])
def test_buffer_refuses_bad_distances(inner, outer):
    with pytest.raises(ValueError):
        unburned_buffer(gs(SQUARE), inner, outer)


def test_buffer_refuses_degrees():
    with pytest.raises(ValueError):
        unburned_buffer(gs(SQUARE).to_crs(4326), 50, 200)


# ====================================================== 3. offset

MASK = np.array([[True, True, False], [True, False, False], [False, True, False]])  # d: .5 .4 .3 NaN


def test_offset_is_mean_of_finite_unburned_pixels():
    out = unburned_offset(band(D), band(MASK))
    assert type(out) is float
    assert out == pytest.approx(0.4, abs=1e-6)


def test_offset_dnbr_subtracts_everywhere():
    d = band(D)
    out = offset_dnbr(d, band(MASK))
    np.testing.assert_allclose(out.values, D - 0.4, atol=1e-6, equal_nan=True)
    assert out.dtype == np.float32
    assert out.name == "offset_dnbr"
    assert out.odc.geobox == d.odc.geobox


def test_constant_change_everywhere_gives_zero():
    out = offset_dnbr(band(np.full((3, 3), 0.05, F32)), band(MASK))
    np.testing.assert_allclose(out.values, 0, atol=1e-7)


def test_offset_refuses_empty_or_all_nan_reference():
    with pytest.raises(ValueError):
        unburned_offset(band(D), band(np.zeros((3, 3), bool)))
    only_nan = np.zeros((3, 3), bool)
    only_nan[2, 1] = True
    with pytest.raises(ValueError):
        unburned_offset(band(D), band(only_nan))


def test_offset_refuses_bad_mask():
    with pytest.raises(TypeError):
        unburned_offset(band(D), band(MASK.astype("uint8")))
    with pytest.raises(ValueError):
        unburned_offset(band(D), band(MASK, origin=(ORIGIN[0] + 20, ORIGIN[1])))
