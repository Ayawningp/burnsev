"""Phase 6 test gates: the notebook's helpers (offline).

The notebook itself is gated in test_notebook.py; these pin down the parts
of it that are real logic, so a wrong half-pixel or a nodata pixel painted
as "high severity" is caught here, not by squinting at a figure.
"""
import json
import subprocess
import sys

import numpy as np
import pytest
import rasterio
import xarray as xr
from affine import Affine
from odc.geo.geobox import GeoBox
from odc.geo.xr import wrap_xr
from rasterio.transform import from_origin

from burnsev import pipeline, viz
from burnsev.clean import read_scale_offset
from burnsev.load import load_bands
from burnsev.output import CSV_COLUMNS
from burnsev.pipeline import OUTPUT_NAMES
from burnsev.severity import NODATA_CLASS
from burnsev.viz import (
    SEVERITY_COLOURS,
    TRUE_COLOUR_BANDS,
    TRUE_COLOUR_RESAMPLING,
    Outputs,
    raster_extent,
    read_outputs,
    read_raster,
    rgb_composite,
    severity_style,
)

UTM = "EPSG:32611"
ORIGIN = from_origin(360000.0, 3771000.0, 20.0, 20.0)


def grid(shape=(3, 4), transform=ORIGIN, crs=UTM):
    return GeoBox(shape, transform, crs)


def write_tif(path, data, transform=ORIGIN, crs=UTM, nodata=None, tags=None):
    data = np.asarray(data)
    if data.ndim == 2:
        data = data[np.newaxis]
    profile = dict(driver="GTiff", count=data.shape[0], height=data.shape[1],
                   width=data.shape[2], dtype=str(data.dtype), transform=transform)
    if crs is not None:
        profile["crs"] = crs
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)
        if tags:
            dst.update_tags(**tags)
    return path


# ============================================================ read_raster

def test_read_raster_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.tif"):
        read_raster(tmp_path / "nope.tif")


def test_read_raster_without_crs_raises(make_geotiff):
    with pytest.raises(ValueError, match="(?i)crs"):
        read_raster(make_geotiff(crs=None))


def test_read_raster_multiband_raises(tmp_path):
    p = write_tif(tmp_path / "two.tif", np.zeros((2, 3, 4), "uint8"))
    with pytest.raises(ValueError, match="2"):
        read_raster(p)


def test_read_raster_keeps_grid_dtype_nodata_and_raw_values(make_geotiff):
    path = make_geotiff()
    da = read_raster(path)
    with rasterio.open(path) as src:
        expected = src.read(1)
        expected_box = GeoBox(src.shape, src.transform, src.crs)
    assert da.dims == ("y", "x")
    assert da.dtype == np.float32
    assert da.odc.geobox == expected_box
    assert da.attrs["nodata"] == -9999.0
    assert isinstance(da.data, np.ndarray), "read eagerly: these are small"
    np.testing.assert_array_equal(da.values, expected)  # nodata NOT masked
    assert da.values[0, 0] == -9999.0


def test_read_raster_uint8_classes_stay_uint8(tmp_path):
    data = np.array([[0, 1, 4, 255]] * 3, dtype="uint8")
    da = read_raster(write_tif(tmp_path / "cls.tif", data, nodata=255))
    assert da.dtype == np.uint8
    assert da.attrs["nodata"] == 255
    np.testing.assert_array_equal(da.values, data)


def test_read_raster_unset_nodata_is_none(tmp_path):
    da = read_raster(write_tif(tmp_path / "plain.tif", np.ones((3, 4), "uint8")))
    assert da.attrs.get("nodata") is None


# ============================================================ read_outputs

@pytest.fixture
def run_dir(phase5_config):
    return pipeline.run(phase5_config).out_dir


def test_read_outputs_reads_all_four(run_dir):
    out = read_outputs(run_dir)
    assert isinstance(out, Outputs)
    assert out.dnbr.dtype == np.float32
    assert out.severity.dtype == np.uint8
    assert out.severity.attrs["nodata"] == NODATA_CLASS
    assert out.dnbr.odc.geobox == out.severity.odc.geobox
    assert out.dnbr.odc.geobox.crs == UTM

    # nodata lines up: no measurement in one <=> no measurement in the other
    np.testing.assert_array_equal(
        np.isnan(out.dnbr.values), out.severity.values == NODATA_CLASS
    )
    assert tuple(out.areas.columns) == CSV_COLUMNS
    assert out.areas["class"].dtype.kind == "i"
    assert out.areas["name"].iloc[-1] == "not_measured"
    assert out.provenance["fire"]["name"] == "synthetic"


@pytest.mark.parametrize("key", list(OUTPUT_NAMES))
def test_read_outputs_missing_file(run_dir, key):
    (run_dir / OUTPUT_NAMES[key]).unlink()
    with pytest.raises(FileNotFoundError, match=OUTPUT_NAMES[key].replace(".", r"\.")):
        read_outputs(run_dir)


def test_read_outputs_files_from_two_runs_raise(run_dir):
    p = run_dir / OUTPUT_NAMES["provenance"]
    prov = json.loads(p.read_text(encoding="utf-8"))
    prov["fire"]["name"] = "some_other_fire"
    p.write_text(json.dumps(prov), encoding="utf-8")
    with pytest.raises(ValueError, match="(?i)fire"):
        read_outputs(run_dir)


def _rewrite(path, *, dtype=None, transform=None):
    with rasterio.open(path) as src:
        data, profile, tags = src.read(), src.profile, src.tags()
    profile.update(driver="GTiff")
    if dtype is not None:
        data = data.astype(dtype)
        profile.update(dtype=dtype, nodata=-1.0)
    if transform is not None:
        profile.update(transform=transform)
    path.unlink()
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)
        dst.update_tags(**tags)


def test_read_outputs_wrong_severity_dtype_raises(run_dir):
    _rewrite(run_dir / OUTPUT_NAMES["severity"], dtype="float32")
    with pytest.raises(ValueError, match="(?i)uint8|dtype"):
        read_outputs(run_dir)


def test_read_outputs_grid_mismatch_raises(run_dir):
    p = run_dir / OUTPUT_NAMES["dnbr"]
    with rasterio.open(p) as src:
        t = src.transform
    _rewrite(p, transform=t @ Affine.translation(1, 0))  # one pixel east
    with pytest.raises(ValueError, match="(?i)grid|geobox"):
        read_outputs(run_dir)


# ============================================================ raster_extent

def test_extent_is_pixel_edges_not_centres():
    da = wrap_xr(np.zeros((3, 4), "float32"), grid())
    left, right, bottom, top = raster_extent(da)
    assert (left, right, bottom, top) == (360000.0, 360080.0, 3770940.0, 3771000.0)
    assert all(type(v) is float for v in (left, right, bottom, top))
    # da.x holds pixel CENTRES: half a pixel (10 m) inside the edge
    assert left == float(da.x.min()) - 10.0
    assert top == float(da.y.max()) + 10.0


def test_extent_matches_rasterio_plotting_extent():
    from rasterio.plot import plotting_extent

    t = from_origin(359990.0, 3770610.0, 20.0, 20.0)
    arr = np.zeros((7, 5), "float32")
    assert raster_extent(wrap_xr(arr, grid((7, 5), t))) == pytest.approx(plotting_extent(arr, t))


def test_extent_needs_a_grid():
    with pytest.raises(ValueError, match="(?i)crs|grid|geobox"):
        raster_extent(xr.DataArray(np.zeros((3, 4)), dims=("y", "x")))


@pytest.mark.parametrize(
    "transform",
    [
        Affine(20.0, 5.0, 360000.0, 0.0, -20.0, 3771000.0),  # sheared
        Affine(20.0, 0.0, 360000.0, 0.0, 20.0, 3769000.0),   # south-up
    ],
    ids=["sheared", "south-up"],
)
def test_extent_refuses_non_north_up(transform):
    with pytest.raises(ValueError):
        raster_extent(wrap_xr(np.zeros((3, 4), "float32"), grid(transform=transform)))


# ============================================================ severity_style

def test_style_paints_each_class_its_colour():
    from matplotlib.colors import BoundaryNorm, ListedColormap, to_hex

    cmap, norm = severity_style()
    assert isinstance(cmap, ListedColormap) and isinstance(norm, BoundaryNorm)
    for k, colour in enumerate(SEVERITY_COLOURS):
        assert to_hex(cmap(norm(k))) == colour, f"class {k}"


def test_style_nodata_and_nan_are_transparent():
    import matplotlib.cm

    cmap, norm = severity_style()
    sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
    rgba = sm.to_rgba(np.array([[0, 4, NODATA_CLASS]], dtype=np.uint8))
    assert rgba[0, 0, 3] == pytest.approx(1.0)
    assert rgba[0, 1, 3] == pytest.approx(1.0)
    assert rgba[0, 2, 3] == 0, "255 (not measured) must not look like a class"
    assert cmap.get_bad()[3] == 0
    masked = sm.to_rgba(np.ma.masked_array([2.0], mask=[True]))
    assert masked[0, 3] == 0


def test_style_custom_colours_and_too_few():
    from matplotlib.colors import to_hex

    cmap, norm = severity_style(("#000000", "#ff0000", "#00ff00"))
    assert [to_hex(cmap(norm(k))) for k in range(3)] == ["#000000", "#ff0000", "#00ff00"]
    with pytest.raises(ValueError):
        severity_style(("#000000",))


def test_importing_viz_does_not_import_matplotlib():
    code = "import sys, burnsev.viz; sys.exit('matplotlib' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


# ============================================================ rgb_composite

def test_rgb_max_reflectance_decided():
    v = viz.RGB_MAX_REFLECTANCE
    assert isinstance(v, float) and 0 < v <= 1, "YOU DECIDE: set RGB_MAX_REFLECTANCE"


@pytest.fixture
def rgb_scene(synthetic_scene):
    items = synthetic_scene["items"]
    ds = load_bands(items, synthetic_scene["aoi"], bands=TRUE_COLOUR_BANDS,
                    resampling=TRUE_COLOUR_RESAMPLING)
    so = {b: read_scale_offset(items[0], b) for b in TRUE_COLOUR_BANDS}
    return ds, so


def expected_brightness(dn, ceiling):
    return np.clip((dn * 1e-4 - 0.1) / ceiling, 0, 1)  # fixture: scale 1e-4, offset -0.1


def test_rgb_layout_values_and_grid(rgb_scene, synthetic_scene):
    ds, so = rgb_scene
    for t, day in enumerate(synthetic_scene["dates"]):
        img = rgb_composite(ds.isel(time=t), so, max_reflectance=0.3)
        assert img.dims == ("y", "x", "band")
        assert list(img["band"].values) == list(TRUE_COLOUR_BANDS)
        assert img.dtype == np.float32
        assert img.odc.geobox == ds.odc.geobox
        vals = img.values
        for i, band in enumerate(TRUE_COLOUR_BANDS):
            want = expected_brightness(synthetic_scene["rgb"][day][band], 0.3)
            np.testing.assert_allclose(vals[..., i], want, rtol=1e-5)


def test_rgb_one_ceiling_for_both_dates(rgb_scene):
    """Post-fire scar is brighter in the fixture; a shared ceiling keeps it so."""
    ds, so = rgb_scene
    pre = rgb_composite(ds.isel(time=0), so, max_reflectance=0.3).values
    post = rgb_composite(ds.isel(time=1), so, max_reflectance=0.3).values
    assert post.mean() > pre.mean()


def test_rgb_clips_to_unit_range(rgb_scene):
    ds, so = rgb_scene
    img = rgb_composite(ds.isel(time=1), so, max_reflectance=0.1).values
    assert np.nanmax(img) == 1.0 and np.nanmin(img) >= 0.0


def _tiny(red, green=(1500, 1500), blue=(1500, 1500), dtype="uint16"):
    g = grid((1, 2))
    return xr.Dataset({
        b: wrap_xr(np.array([v], dtype=dtype), g)
        for b, v in zip(TRUE_COLOUR_BANDS, (red, green, blue))
    })


SO = {b: (1e-4, -0.1) for b in TRUE_COLOUR_BANDS}


def test_rgb_nodata_is_nan_and_negative_reflectance_clips_to_zero():
    img = rgb_composite(_tiny(red=(0, 500)), SO, max_reflectance=0.3).values
    assert np.isnan(img[0, 0, 0]), "DN 0 is nodata -> NaN"
    assert np.isfinite(img[0, 0, 1]), "only the band with nodata goes NaN"
    assert img[0, 1, 0] == 0.0, "DN 500 -> reflectance -0.05 -> clipped to 0"


def test_rgb_float_input_raises():
    with pytest.raises(TypeError):
        rgb_composite(_tiny(red=(1500, 1500), dtype="float32"), SO, max_reflectance=0.3)


def test_rgb_requires_single_date(rgb_scene):
    ds, so = rgb_scene
    with pytest.raises(ValueError, match="(?i)time"):
        rgb_composite(ds, so, max_reflectance=0.3)


def test_rgb_missing_band_or_scale(rgb_scene):
    ds, so = rgb_scene
    with pytest.raises(ValueError, match="blue"):
        rgb_composite(ds.isel(time=0).drop_vars("blue"), so, max_reflectance=0.3)
    with pytest.raises(ValueError, match="green"):
        rgb_composite(ds.isel(time=0), {k: v for k, v in so.items() if k != "green"},
                      max_reflectance=0.3)


def test_rgb_ceiling_default_and_validation(monkeypatch):
    ds = _tiny(red=(1600, 1600))
    monkeypatch.setattr(viz, "RGB_MAX_REFLECTANCE", None)
    with pytest.raises(ValueError):
        rgb_composite(ds, SO)
    with pytest.raises(ValueError):
        rgb_composite(ds, SO, max_reflectance=0.0)
    monkeypatch.setattr(viz, "RGB_MAX_REFLECTANCE", 0.3)
    np.testing.assert_allclose(rgb_composite(ds, SO).values[0, 0, 0], 0.2, rtol=1e-5)
