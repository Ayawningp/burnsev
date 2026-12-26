"""Shared offline fixtures for the burnsev test suite."""
import importlib
import os

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

NODATA = -9999.0


@pytest.fixture(scope="session")
def crs_mod(tmp_path_factory):
    """Import burnsev.crs from inside a throwaway directory.

    If the module still has import-time side effects (writing files),
    they land in a temp dir instead of the repo. test_import_has_no_side_effects
    is the test that actually catches them.
    """
    old_cwd = os.getcwd()
    os.chdir(tmp_path_factory.mktemp("import_sandbox"))
    try:
        return importlib.import_module("burnsev.crs")
    finally:
        os.chdir(old_cwd)


@pytest.fixture
def make_geotiff(tmp_path):
    """Factory: write a tiny float32 GeoTIFF and return its path.

    Pass crs=None to write a raster with no CRS at all.
    """

    def _make(crs="EPSG:32611", transform=None, shape=(20, 30), name="tiny.tif"):
        if transform is None:
            transform = from_origin(420000.0, 3730000.0, 10.0, 10.0)
        data = np.arange(shape[0] * shape[1], dtype="float32").reshape(shape)
        data[0, 0] = NODATA  # one explicit nodata pixel
        path = tmp_path / name
        profile = dict(
            driver="GTiff",
            height=shape[0],
            width=shape[1],
            count=1,
            dtype="float32",
            transform=transform,
            nodata=NODATA,
        )
        if crs is not None:
            profile["crs"] = crs
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(data, 1)
        return path

    return _make


# --------------------------------------------------------------------------
# Phase 2: tiny synthetic COGs + STAC items that point at them on disk
# --------------------------------------------------------------------------
#
# Layout (all in EPSG:32611, 20 m pixels on the global 20 m grid):
#
#   y 3771000 +--------------------+
#             | WEST tile          |
#             |  x 359000..360600  |  EAST tile x 360400..362000 overlaps
#             |       +-AOI-+      |  the west one by 200 m; the AOI
#             |       |     |      |  straddles the seam, so only the two
#   y 3769000 +-------+-----+------+  tiles together cover it.
#
#   AOI: x 360005..360995, y 3770005..3770595 (deliberately off-grid),
#   handed to the code in EPSG:4326 like Phase 1's AOI.
#
# Two dates, two tiles each, 20 s apart (same overpass):
#   2024-12-28  pre:  nir08 = 3000, swir22 = 1500
#   2025-02-06  post: nir08 = 1500, swir22 = 3000   (burned: NIR down, SWIR up)
# SCL is a checkerboard of class 4 (vegetation) and 8 (cloud medium prob.),
# keyed to absolute pixel position so the tiles agree in the overlap. Any
# averaging resampler turns it into values that are not 4 or 8.

S2_EPSG = 32611
S2_RES = 20
SYN_TILES = {"WEST": (359000, 3769000, 360600, 3771000), "EAST": (360400, 3769000, 362000, 3771000)}
SYN_AOI_UTM = (360005.0, 3770005.0, 360995.0, 3770595.0)
SYN_DATES = {
    "2024-12-28": {"nir08": 3000, "swir22": 1500},
    "2025-02-06": {"nir08": 1500, "swir22": 3000},
}
# Phase 6: true-colour bands for the demo notebook. Vegetation before
# (dark, a little greener), a brighter grey-brown scar after.
SYN_RGB = {
    "2024-12-28": {"red": 1300, "green": 1500, "blue": 1250},
    "2025-02-06": {"red": 2600, "green": 2400, "blue": 2200},
}
SCL_CLASSES = (4, 8)
COG_TYPE = "image/tiff; application=geotiff; profile=cloud-optimized"


def _scl_checkerboard(bounds):
    minx, _, maxx, maxy = bounds
    w = int((maxx - minx) // S2_RES)
    h = int((maxy - bounds[1]) // S2_RES)
    col0, row0 = int(minx // S2_RES), int(-maxy // S2_RES)
    rows, cols = np.indices((h, w))
    parity = (rows + row0 + cols + col0) % 2
    return np.where(parity == 0, SCL_CLASSES[0], SCL_CLASSES[1]).astype("uint8")


def _write_cog(path, data, bounds):
    h, w = data.shape
    with rasterio.open(
        path, "w", driver="COG", height=h, width=w, count=1, dtype=str(data.dtype),
        crs=f"EPSG:{S2_EPSG}", transform=from_origin(bounds[0], bounds[3], S2_RES, S2_RES),
        nodata=0,
    ) as dst:
        dst.write(data, 1)


def _footprint_4326(bounds):
    from pyproj import Transformer

    to_ll = Transformer.from_crs(S2_EPSG, 4326, always_xy=True)
    minx, miny, maxx, maxy = bounds
    ring = [to_ll.transform(x, y) for x, y in ((minx, miny), (maxx, miny), (maxx, maxy), (minx, maxy))]
    ring.append(ring[0])
    lons, lats = zip(*ring)
    return {"type": "Polygon", "coordinates": [[list(p) for p in ring]]}, [min(lons), min(lats), max(lons), max(lats)]


def _stac_item(item_id, when, bounds, hrefs):
    minx, miny, maxx, maxy = bounds
    shape_ = [int((maxy - miny) // S2_RES), int((maxx - minx) // S2_RES)]
    geometry, bbox = _footprint_4326(bounds)
    assets = {}
    for band, href in hrefs.items():
        rb = {"nodata": 0, "data_type": "uint8" if band == "scl" else "uint16", "spatial_resolution": S2_RES}
        if band != "scl":
            rb.update(scale=0.0001, offset=-0.1)  # as in real sentinel-2-c1-l2a items
        assets[band] = {
            "href": str(href), "type": COG_TYPE, "roles": ["data"],
            "proj:shape": shape_, "proj:transform": [S2_RES, 0, minx, 0, -S2_RES, maxy],
            "raster:bands": [rb],
        }
    return {
        "type": "Feature", "stac_version": "1.0.0", "id": item_id,
        "stac_extensions": [
            "https://stac-extensions.github.io/projection/v1.1.0/schema.json",
            "https://stac-extensions.github.io/raster/v1.1.0/schema.json",
            "https://stac-extensions.github.io/eo/v1.1.0/schema.json",
        ],
        "geometry": geometry, "bbox": bbox,
        "properties": {"datetime": when, "proj:epsg": S2_EPSG, "eo:cloud_cover": 0.0},
        "links": [], "assets": assets,
    }


@pytest.fixture(scope="session")
def synthetic_scene(tmp_path_factory):
    """Write the COGs once per session; return items, AOIs and expected values."""
    import geopandas as gpd
    from shapely.geometry import box

    root = tmp_path_factory.mktemp("cogs")
    items = []
    for day, refl in SYN_DATES.items():
        for k, (tile, bounds) in enumerate(SYN_TILES.items()):
            w = int((bounds[2] - bounds[0]) // S2_RES)
            h = int((bounds[3] - bounds[1]) // S2_RES)
            hrefs = {}
            dn = {**refl, **SYN_RGB[day]}
            for band in ("nir08", "swir22", "scl", "red", "green", "blue"):
                data = _scl_checkerboard(bounds) if band == "scl" else np.full((h, w), dn[band], "uint16")
                hrefs[band] = root / f"{tile}_{day}_{band}.tif"
                _write_cog(hrefs[band], data, bounds)
            when = f"{day}T18:45:{k * 20:02d}Z"  # same overpass, 20 s apart
            items.append(_stac_item(f"SYN_{tile}_{day.replace('-', '')}", when, bounds, hrefs))

    aoi_utm = gpd.GeoSeries([box(*SYN_AOI_UTM)], crs=S2_EPSG)
    return {
        "items": items,
        "aoi": aoi_utm.to_crs(4326),  # what the code receives
        "aoi_utm": aoi_utm,           # what the tests measure against
        "dates": list(SYN_DATES),
        "values": SYN_DATES,
        "rgb": SYN_RGB,
        "missing_dir": root / "does_not_exist",
    }


# --------------------------------------------------------------------------
# Phase 5: the synthetic scene as files on disk, and a FireConfig for it
# --------------------------------------------------------------------------

@pytest.fixture
def phase5_inputs(tmp_path, synthetic_scene):
    """A saved STAC search (hrefs point at the local COGs) and a perimeter file.

    The perimeter is the synthetic AOI, so the results match Phase 4's
    end-to-end tests.
    """
    import json

    import geopandas as gpd

    items = tmp_path / "items.json"
    items.write_text(
        json.dumps({"type": "FeatureCollection", "features": synthetic_scene["items"]}),
        encoding="utf-8",
    )
    perimeter = tmp_path / "perimeter.geojson"
    gpd.GeoDataFrame(geometry=synthetic_scene["aoi"]).to_file(perimeter, driver="GeoJSON")
    return {"items": items, "perimeter": perimeter, "aoi_utm": synthetic_scene["aoi_utm"]}


@pytest.fixture
def phase5_config(tmp_path, phase5_inputs):
    """FireConfig for the synthetic scene, writing under tmp_path/out."""
    from datetime import date

    from burnsev.config import FireConfig

    return FireConfig(
        name="synthetic",
        perimeter=phase5_inputs["perimeter"],
        fire_start=date(2025, 1, 7),
        fire_end=date(2025, 1, 31),
        pre_window=(date(2024, 12, 1), date(2025, 1, 6)),
        post_window=(date(2025, 2, 1), date(2025, 2, 28)),
        out_dir=tmp_path / "out",
        items=phase5_inputs["items"],
    )


# --------------------------------------------------------------------------
# Phase 9: several fires as config files
# --------------------------------------------------------------------------

@pytest.fixture
def batch_configs(tmp_path, phase5_inputs):
    """TOML files for two good fires and two broken ones, as ``{name: path}``.

    alpha_2025 is the Phase 5 synthetic fire; beta_2025 is its western half, so
    the two have different areas. Every clear pixel is class 4 and the SCL
    checkerboard masks about half, as in Phases 4-5.
    """
    import geopandas as gpd
    from shapely.geometry import box

    minx, miny, _, maxy = SYN_AOI_UTM
    west = gpd.GeoSeries([box(minx, miny, minx + 500, maxy)], crs=S2_EPSG).to_crs(4326)
    west.to_file(tmp_path / "west.geojson", driver="GeoJSON")

    def write(name, perimeter, extra=""):
        path = tmp_path / f"{name}.toml"
        path.write_text(
            f'name = "{name}"\nperimeter = "{perimeter}"\n'
            f'items = "{phase5_inputs["items"].name}"\nout_dir = "out"\n'
            "fire_start = 2025-01-07\nfire_end = 2025-01-31\n"
            "pre_window = [2024-12-01, 2025-01-06]\n"
            "post_window = [2025-02-01, 2025-02-28]\n" + extra,
            encoding="utf-8",
        )
        return path

    return {
        "alpha": write("alpha_2025", phase5_inputs["perimeter"].name,
                       'display_name = "Alpha"\nbiome = "chaparral"\n'),
        "beta": write("beta_2025", "west.geojson"),
        "no_perimeter": write("no_perimeter", "gone.geojson"),  # loads, fails to run
        "typo": write("typo", "west.geojson", "thresholdz = [0.1]\n"),  # doesn't load
    }


# --------------------------------------------------------------------------
# Phase 10: hand-drawn zones over the synthetic scene
# --------------------------------------------------------------------------
#
#     x 359900      360410                361100
#       +-------------+----------------------+  y 3770700
#       |             |  ...0200           / |
#       |   ...0100   |             /        |   The AOI is inside the outer
#       |             |     /        ...0300 |   rectangle. The borders run
#       +-------------+----------------------+   y 3769900   through pixels.
#
# ...0900 is 5 km east, in no fire.

@pytest.fixture
def zones_utm():
    """The four zones in EPSG:32611, with Census-like columns."""
    import geopandas as gpd
    from shapely.geometry import Polygon, box

    return gpd.GeoDataFrame(
        {
            "GEOID": ["06037000100", "06037000200", "06037000300", "06037000900"],
            "NAMELSAD": ["Census Tract 1", "Census Tract 2", "Census Tract 3", "Census Tract 9"],
        },
        geometry=[
            box(359900, 3769900, 360410, 3770700),
            Polygon([(360410, 3769900), (361100, 3770700), (360410, 3770700)]),
            Polygon([(360410, 3769900), (361100, 3769900), (361100, 3770700)]),
            box(366000, 3769900, 366500, 3770700),
        ],
        crs=S2_EPSG,
    )


@pytest.fixture
def zones_file(tmp_path, zones_utm):
    """The zones as a GeoPackage in EPSG:4269 (NAD83), the CRS of Census files."""
    path = tmp_path / "tracts.gpkg"
    zones_utm.to_crs(4269).to_file(path, driver="GPKG")
    return path


# --------------------------------------------------------------------------
# Phase 11: a fire that recovers on schedule
# --------------------------------------------------------------------------
#
# Same tiles and AOI as the synthetic scene. NIR + SWIR reflectance is always
# 0.25, so NBR alone fixes both bands. NBR per land type:
#
#     date         WEST   EAST   CONTROL  clouds                       offset
#     2024-12-28    0.6    0.6    0.6     clear                         -0.1   pre
#     2025-02-06   -0.6    0.2    0.6     clear                         -0.1   post
#     2025-03-08   -0.3    0.4    0.8     clear                         -0.1
#     2025-03-18   (0.96 everywhere)      all cloud: must not count     -0.1
#     2025-04-10   (0.96 everywhere)      all cloud: April is empty     -0.1
#     (May: no scene at all)
#     2025-06-06    0.0    0.6    0.6     clear on "white" pixels only  -0.1
#     2025-06-16    0.0    0.6    0.6     clear on "black" pixels only   0     older baseline
#
# WEST (x < 360500) lost 1.2: class 4. R = 0.25 in March, 0.5 in June.
# EAST (x >= 360500) lost 0.4: class 2. R = 0.5 in March, 1.0 in June.
# CONTROL is everything more than 100 m outside the AOI. It rises by 0.2 in
# March, so part of March's "recovery" is only spring.

REC_SPLIT_X = 360500
REC_DATES = {  # date: (NBR west, east, control, SCL rule, offset)
    "2024-12-28": (0.6, 0.6, 0.6, "clear", -0.1),
    "2025-02-06": (-0.6, 0.2, 0.6, "clear", -0.1),
    "2025-03-08": (-0.3, 0.4, 0.8, "clear", -0.1),
    "2025-03-18": (0.96, 0.96, 0.96, "cloud", -0.1),
    "2025-04-10": (0.96, 0.96, 0.96, "cloud", -0.1),
    "2025-06-06": (0.0, 0.6, 0.6, "white", -0.1),
    "2025-06-16": (0.0, 0.6, 0.6, "black", 0.0),
}


@pytest.fixture(scope="session")
def recovery_scene(tmp_path_factory):
    """COGs and items for ``REC_DATES``, and the synthetic AOI."""
    import geopandas as gpd
    from shapely.geometry import box

    root = tmp_path_factory.mktemp("recovery_cogs")
    items = []
    for day, (west, east, control, rule, offset) in REC_DATES.items():
        for k, (tile, bounds) in enumerate(SYN_TILES.items()):
            board = _scl_checkerboard(bounds)
            h, w = board.shape
            x = bounds[0] + S2_RES * (np.arange(w) + 0.5)
            y = bounds[3] - S2_RES * (np.arange(h) + 0.5)
            near = ((x > SYN_AOI_UTM[0] - 100) & (x < SYN_AOI_UTM[2] + 100)
                    & (y[:, None] > SYN_AOI_UTM[1] - 100) & (y[:, None] < SYN_AOI_UTM[3] + 100))
            value = np.where(near, np.where(x < REC_SPLIT_X, west, east), control)
            data = {
                "nir08": np.rint((0.125 * (1 + value) - offset) / 0.0001).astype("uint16"),
                "swir22": np.rint((0.125 * (1 - value) - offset) / 0.0001).astype("uint16"),
                "scl": {"clear": np.full_like(board, 4), "cloud": np.full_like(board, 9),
                        "white": board, "black": np.where(board == 4, 8, 4).astype("uint8")}[rule],
            }
            hrefs = {}
            for band, values in data.items():
                hrefs[band] = root / f"{tile}_{day}_{band}.tif"
                _write_cog(hrefs[band], values, bounds)
            item = _stac_item(f"REC_{tile}_{day.replace('-', '')}", f"{day}T18:45:{k * 20:02d}Z", bounds, hrefs)
            for band in ("nir08", "swir22"):
                item["assets"][band]["raster:bands"][0]["offset"] = offset
            items.append(item)

    aoi_utm = gpd.GeoSeries([box(*SYN_AOI_UTM)], crs=S2_EPSG)
    return {"items": items, "aoi": aoi_utm.to_crs(4326), "aoi_utm": aoi_utm}


@pytest.fixture
def recovery_config(tmp_path, recovery_scene):
    """A FireConfig for it, offline, writing under tmp_path/out."""
    import json
    from datetime import date

    import geopandas as gpd

    from burnsev.config import FireConfig

    items = tmp_path / "rec_items.json"
    items.write_text(json.dumps({"type": "FeatureCollection", "features": recovery_scene["items"]}),
                     encoding="utf-8")
    perimeter = tmp_path / "rec_perimeter.geojson"
    gpd.GeoDataFrame(geometry=recovery_scene["aoi"]).to_file(perimeter, driver="GeoJSON")
    return FireConfig(
        name="rec_2025", perimeter=perimeter, items=items, out_dir=tmp_path / "out",
        fire_start=date(2025, 1, 7), fire_end=date(2025, 1, 31),
        pre_window=(date(2024, 12, 1), date(2025, 1, 6)),
        post_window=(date(2025, 2, 1), date(2025, 2, 28)),
    )
