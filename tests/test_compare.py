"""Phase 4 diagnostic gates: inside-vs-outside dNBR samples (offline).

The end-to-end tests use Phase 2's ``synthetic_scene``. Its dNBR is 1.2 on
every clear pixel inside AND outside the AOI, so they check plumbing (grid,
masks, NaN handling), not separation. Separation is what your live
Palisades run shows.

The network is blocked for every test in this file.
"""
import math
import socket

import geopandas as gpd
import numpy as np
import pytest
from affine import Affine
from odc.geo.geobox import GeoBox
from odc.geo.xr import wrap_xr
from shapely.geometry import Polygon, box

from burnsev.clean import clean_pair
from burnsev.compare import Samples, buffer_aoi, dnbr_samples, reference_ring
from burnsev.crs import CRSMismatchError
from burnsev.load import load_bands
from burnsev.severity import dnbr, perimeter_mask

SO = {"nir08": (0.0001, -0.1), "swir22": (0.0001, -0.1)}
ORIGIN = (360000.0, 3770400.0)
UTM = "EPSG:32611"
F32 = np.float32
nan = np.nan


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise RuntimeError("network access attempted in an offline test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def band(arr, res=20, origin=ORIGIN, chunk=2):
    arr = np.asarray(arr)
    g = GeoBox(arr.shape, Affine(res, 0, origin[0], 0, -res, origin[1]), UTM)
    out = wrap_xr(arr, g)
    return out.chunk({d: chunk for d in out.dims})


def gs(*geoms, crs=UTM):
    return gpd.GeoSeries(list(geoms), crs=crs)


SQUARE = box(360000, 3769000, 361000, 3770000)  # 1 km x 1 km, P = 4000 m


def ring_area(perimeter_len, area, w, g=0.0):
    """Area between distance g and g+w from a convex polygon's boundary
    (Steiner formula: buffer(r) area = A + P r + pi r^2)."""
    outer = area + perimeter_len * (g + w) + math.pi * (g + w) ** 2
    inner = area + perimeter_len * g + math.pi * g ** 2
    return outer - inner


# ====================================================== 1. buffer_aoi

@pytest.fixture
def aoi_4326():
    return gs(SQUARE).to_crs(4326)


def test_buffer_returns_4326_geoseries(aoi_4326):
    out = buffer_aoi(aoi_4326, 500)
    assert isinstance(out, gpd.GeoSeries)
    assert out.crs.to_epsg() == 4326


def test_buffer_is_in_metres(aoi_4326):
    # 500 m around a 1 km square. Buffering in degrees would give ~0.45 deg,
    # tens of kilometres.
    out_utm = buffer_aoi(aoi_4326, 500).to_crs(UTM)
    expected = 1e6 + 4000 * 500 + math.pi * 500 ** 2
    assert out_utm.area.sum() == pytest.approx(expected, rel=2e-3)


def test_buffer_contains_original(aoi_4326):
    out = buffer_aoi(aoi_4326, 100)
    assert out.union_all().contains(aoi_4326.union_all())


def test_buffer_does_not_modify_input(aoi_4326):
    before = aoi_4326.copy()
    buffer_aoi(aoi_4326, 100)
    assert aoi_4326.crs.to_epsg() == 4326
    assert aoi_4326.geom_equals(before).all()


def test_buffer_refuses_non_4326_input():
    with pytest.raises(CRSMismatchError):
        buffer_aoi(gs(SQUARE), 100)


def test_buffer_refuses_geographic_working_crs(aoi_4326):
    with pytest.raises(ValueError):
        buffer_aoi(aoi_4326, 100, crs="EPSG:4326")


@pytest.mark.parametrize("d", [0, -100])
def test_buffer_refuses_non_positive_distance(aoi_4326, d):
    with pytest.raises(ValueError):
        buffer_aoi(aoi_4326, d)


# ====================================================== 2. reference_ring

def test_ring_is_one_geometry_in_same_crs():
    ring = reference_ring(gs(SQUARE), 100)
    assert isinstance(ring, gpd.GeoSeries)
    assert len(ring) == 1
    assert ring.crs.to_epsg() == 32611


def test_ring_area_matches_steiner_formula():
    ring = reference_ring(gs(SQUARE), 100)
    assert ring.area.sum() == pytest.approx(ring_area(4000, 1e6, 100), rel=2e-3)


def test_ring_area_with_gap():
    ring = reference_ring(gs(SQUARE), 100, gap_m=50)
    assert ring.area.sum() == pytest.approx(ring_area(4000, 1e6, 100, g=50), rel=2e-3)


def test_ring_does_not_overlap_perimeter():
    ring = reference_ring(gs(SQUARE), 100).union_all()
    assert ring.intersection(SQUARE).area == pytest.approx(0, abs=1e-6)


def test_ring_starts_at_gap():
    ring = reference_ring(gs(SQUARE), 100, gap_m=50).union_all()
    assert ring.distance(SQUARE) == pytest.approx(50, abs=0.5)


def test_ring_excludes_holes():
    # A 200 m unburned island. buffer(100) closes it completely, so
    # "buffer minus perimeter" would put the whole island in the ring.
    x0, y0 = 360000, 3769000
    outer = [(x0, y0), (x0 + 1000, y0), (x0 + 1000, y0 + 1000), (x0, y0 + 1000)]
    hole = [(x0 + 400, y0 + 400), (x0 + 600, y0 + 400), (x0 + 600, y0 + 600), (x0 + 400, y0 + 600)]
    ring = reference_ring(gs(Polygon(outer, [hole])), 100).union_all()
    assert ring.intersection(Polygon(hole)).area == pytest.approx(0, abs=1e-6)


def test_ring_avoids_every_polygon():
    a = box(360000, 3769000, 360100, 3769100)
    b = box(360150, 3769000, 360250, 3769100)  # 50 m east of a
    ring = reference_ring(gs(a, b), 100).union_all()
    assert ring.intersection(a).area == pytest.approx(0, abs=1e-6)
    assert ring.intersection(b).area == pytest.approx(0, abs=1e-6)


def test_ring_accepts_geodataframe():
    ring = reference_ring(gpd.GeoDataFrame(geometry=gs(SQUARE)), 100)
    assert ring.area.sum() > 0


def test_ring_refuses_geographic_crs():
    with pytest.raises(ValueError):
        reference_ring(gs(SQUARE).to_crs(4326), 100)


@pytest.mark.parametrize("width, gap", [(0, 0), (-10, 0), (100, -1)])
def test_ring_refuses_bad_distances(width, gap):
    with pytest.raises(ValueError):
        reference_ring(gs(SQUARE), width, gap_m=gap)


def test_ring_refuses_empty_perimeter():
    with pytest.raises(ValueError):
        reference_ring(gpd.GeoSeries([], crs=UTM), 100)


# ====================================================== 3. dnbr_samples

D = np.array(
    [
        [0.9, 0.8, 0.0, 0.1],
        [nan, 0.7, -0.1, nan],
        [0.6, 0.5, 0.05, 0.02],
        [nan, nan, nan, nan],
    ],
    F32,
)
INSIDE = np.zeros((4, 4), bool)
INSIDE[:3, :2] = True          # 6 pixels, 1 NaN
OUTSIDE = np.zeros((4, 4), bool)
OUTSIDE[:3, 2:] = True         # 6 pixels, 1 NaN


def test_samples_values_in_row_major_order():
    s = dnbr_samples(band(D), band(INSIDE), band(OUTSIDE))
    assert isinstance(s, Samples)
    np.testing.assert_allclose(s.inside, [0.9, 0.8, 0.7, 0.6, 0.5])
    np.testing.assert_allclose(s.outside, [0.0, 0.1, -0.1, 0.05, 0.02], atol=1e-7)


def test_samples_are_1d_numpy_same_dtype():
    s = dnbr_samples(band(D), band(INSIDE), band(OUTSIDE))
    for a in (s.inside, s.outside):
        assert type(a) is np.ndarray
        assert a.ndim == 1
        assert a.dtype == np.float32
        assert np.isfinite(a).all()


def test_samples_valid_fractions():
    s = dnbr_samples(band(D), band(INSIDE), band(OUTSIDE))
    assert s.inside_valid_fraction == pytest.approx(5 / 6)
    assert s.outside_valid_fraction == pytest.approx(5 / 6)
    assert type(s.inside_valid_fraction) is float
    assert type(s.outside_valid_fraction) is float


def test_samples_refuse_overlapping_masks():
    out = OUTSIDE.copy()
    out[0, 0] = True  # also inside
    with pytest.raises(ValueError):
        dnbr_samples(band(D), band(INSIDE), band(out))


@pytest.mark.parametrize("side", ["inside", "outside"])
def test_samples_refuse_empty_mask(side):
    masks = {"inside": band(INSIDE), "outside": band(OUTSIDE)}
    masks[side] = band(np.zeros((4, 4), bool))
    with pytest.raises(ValueError, match=side):
        dnbr_samples(band(D), masks["inside"], masks["outside"])


def test_samples_refuse_all_nan_side():
    out = np.zeros((4, 4), bool)
    out[3, :] = True  # the all-NaN row
    with pytest.raises(ValueError, match="outside"):
        dnbr_samples(band(D), band(INSIDE), band(out))


def test_samples_refuse_non_bool_masks():
    with pytest.raises(TypeError):
        dnbr_samples(band(D), band(INSIDE.astype("uint8")), band(OUTSIDE))


def test_samples_refuse_mismatched_grids():
    shifted = band(OUTSIDE, origin=(ORIGIN[0] + 20, ORIGIN[1]))
    with pytest.raises(ValueError):
        dnbr_samples(band(D), band(INSIDE), shifted)


# ====================================================== 4. end to end

def _dnbr_for(scene, aoi):
    ds = load_bands(scene["items"], aoi)
    cp = clean_pair(ds.isel(time=0), ds.isel(time=1), SO)
    return dnbr(cp.pre, cp.post)


def test_e2e_unbuffered_load_has_no_outside(synthetic_scene):
    # The trap: the grid hugs the AOI's bounding box, so a ring outside the
    # AOI lands on no pixel at all.
    d = _dnbr_for(synthetic_scene, synthetic_scene["aoi"])
    perim = synthetic_scene["aoi_utm"]
    inside = perimeter_mask(perim, d)
    outside = perimeter_mask(reference_ring(perim, 100), d)
    with pytest.raises(ValueError, match="outside"):
        dnbr_samples(d, inside, outside)


def test_e2e_buffered_load_gives_both_sides(synthetic_scene):
    d = _dnbr_for(synthetic_scene, buffer_aoi(synthetic_scene["aoi"], 200))
    perim = synthetic_scene["aoi_utm"]
    s = dnbr_samples(
        d, perimeter_mask(perim, d), perimeter_mask(reference_ring(perim, 100), d)
    )
    assert s.inside.size > 0 and s.outside.size > 0
    np.testing.assert_allclose(s.inside, 1.2, atol=1e-5)
    np.testing.assert_allclose(s.outside, 1.2, atol=1e-5)
    assert 0.3 < s.inside_valid_fraction < 0.7  # SCL checkerboard
    assert 0.3 < s.outside_valid_fraction < 0.7
