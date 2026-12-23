"""Phase 8 test gates, part 2: the sensitivity sweep (offline).

End-to-end world: Phase 2's ``synthetic_scene`` plus a second, cloudier post
date (2025-02-16) whose bands are the PRE-fire files. So:

    post 2025-02-06 (rank 1): dNBR = 1.2 on every clear pixel, inside and out
    post 2025-02-16 (rank 2): dNBR = 0 on every clear pixel

NBR_pre = 0.6 everywhere. On rank 1 plain dNBR says "high", while the offset
is also 1.2, so offset dNBR, RdNBR and RBR are all 0 -> "unchanged".
"""
import copy
import json
import socket
from dataclasses import replace
from datetime import date
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from affine import Affine
from odc.geo.geobox import GeoBox
from odc.geo.xr import wrap_xr
from shapely.geometry import Point

from burnsev import pipeline
from burnsev.sensitivity import (
    FACT_AGREEMENT_COLUMNS,
    FACT_SENSITIVITY_COLUMNS,
    INDEX_SPECS,
    NOT_MEASURED,
    SHIFTS,
    IndexSpec,
    agreement_rows,
    area_rows,
    compute_indices,
    sensitivity_sweep,
    shift_thresholds,
)
from burnsev.severity import NODATA_CLASS, classify
from burnsev.stac import NoSceneError, load_items, post_candidates, select_scenes
from burnsev.validate import Crosswalk, load_crosswalk, write_parquet

REPO = Path(__file__).resolve().parents[1]
STAC_FIXTURE = Path(__file__).parent / "fixtures" / "stac" / "palisades_search.json"
UTM = "EPSG:32611"
ORIGIN = (360000.0, 3770400.0)
F32 = np.float32
nan = np.nan
FIRE = (date(2025, 1, 7), date(2025, 1, 31))


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise RuntimeError("network access attempted in an offline test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def band(arr):
    arr = np.asarray(arr)
    return wrap_xr(arr, GeoBox(arr.shape, Affine(20, 0, ORIGIN[0], 0, -20, ORIGIN[1]), UTM))


# ====================================================== 0. your written-down decisions

def test_repo_parks_crosswalk_is_filled_in():
    """Fails until you fill configs/crosswalk_dins_parks.toml. Commit it before the live run."""
    parks = load_crosswalk(REPO / "configs" / "crosswalk_dins_parks.toml", n_classes=4)
    effis = load_crosswalk(REPO / "configs" / "crosswalk_dins.toml", n_classes=5)
    assert (parks.labels, parks.reference, parks.skip) == (effis.labels, effis.reference, effis.skip)


def test_specs_and_shifts_are_consistent():
    for name, spec in INDEX_SPECS.items():
        assert len(spec.class_names) == len(spec.thresholds) + 1, name
        assert all(0 < t < 1 for t in spec.thresholds), f"{name}: published values are x1000"
    assert 0.0 in SHIFTS and len(set(SHIFTS)) == len(SHIFTS)


def test_classify_replaces_the_stale_nodata_tag():
    """A Phase 4 bug that Phase 8 exposes. Fix it in ``severity.classify``.

    The raw bands say ``nodata = 0``. xarray copies attrs through arithmetic,
    so that tag reaches the class raster, where 0 means "unburned". Then
    ``sample_classes`` honours it and drops every unburned point as NoData.
    Phase 7 escaped because it re-reads severity.tif, which says 255.
    """
    d = band(np.array([[0.0, 0.5]], F32))
    d.attrs["nodata"] = 0
    assert classify(d).odc.nodata == NODATA_CLASS
    assert d.attrs["nodata"] == 0  # the input is not modified


# ====================================================== 1. post_candidates

@pytest.fixture(scope="module")
def palisades():
    items = load_items(STAC_FIXTURE)
    footprints = gpd.GeoDataFrame.from_features(items, crs="EPSG:4326").geometry
    centre = footprints.iloc[0].centroid.buffer(0.01)
    return items, gpd.GeoSeries([centre], crs="EPSG:4326")


def test_post_candidates_on_real_search(palisades):
    items, aoi = palisades
    before = copy.deepcopy(items)
    out = post_candidates(items, aoi, *FIRE, n=2)
    assert [[it["id"] for it in scene] for scene in out] == [
        ["S2C_T11SLT_20250221T183723_L2A"],  # 5 % cloud, the Phase 5 scene
        ["S2C_T11SLT_20250201T184431_L2A"],  # 16 % cloud
    ]
    assert out[0] == select_scenes(items, aoi, *FIRE)[1]
    assert items == before


def test_post_candidates_drops_whole_dates(synthetic_scene, two_post_items):
    # Two tiles per date: the runner-up is another DATE, not the other tile.
    out = post_candidates(two_post_items, synthetic_scene["aoi"], *FIRE, n=2)
    assert [len(scene) for scene in out] == [2, 2]
    assert [scene[0]["properties"]["datetime"][:10] for scene in out] == ["2025-02-06", "2025-02-16"]


def test_post_candidates_when_each_tile_covers_the_aoi(two_post_items):
    # In the 200 m tile overlap one tile alone is "usable": dropping only one
    # item of the winning date would return that same date again.
    aoi = gpd.GeoSeries([Point(360500, 3770300).buffer(50)], crs=UTM).to_crs(4326)
    out = post_candidates(two_post_items, aoi, *FIRE, n=2)
    assert [scene[0]["properties"]["datetime"][:10] for scene in out] == ["2025-02-06", "2025-02-16"]


def test_post_candidates_too_few_or_bad_n(palisades):
    items, aoi = palisades
    with pytest.raises(NoSceneError):
        post_candidates(items, aoi, *FIRE, n=3)
    with pytest.raises(NoSceneError):
        post_candidates(items, aoi, *FIRE, n=2, max_cloud=10)
    with pytest.raises(ValueError):
        post_candidates(items, aoi, *FIRE, n=0)


# ====================================================== 2. shift_thresholds

def test_shift_is_relative():
    out = shift_thresholds((0.1, 0.4), 0.2)
    assert out == pytest.approx((0.12, 0.48))
    assert type(out) is tuple and all(type(t) is float for t in out)


def test_zero_shift_changes_nothing():
    for spec in INDEX_SPECS.values():
        assert shift_thresholds(spec.thresholds, 0.0) == spec.thresholds


@pytest.mark.parametrize("bad", [-1.0, -2.0, nan, np.inf])
def test_shift_refuses_nonsense(bad):
    with pytest.raises(ValueError):
        shift_thresholds((0.1, 0.4), bad)


# ====================================================== 3. compute_indices

PRE = np.full((4, 4), 0.25, F32)          # sqrt = 0.5, + 1.001 = 1.251
DN = np.full((4, 4), 0.45, F32)
DN[3, :] = 0.05                            # the unburned row
DN[0, 0] = nan
UNBURNED = np.zeros((4, 4), bool)
UNBURNED[3, :] = True


def test_compute_indices_values():
    out = compute_indices(band(PRE).chunk(2), band(DN).chunk(2), band(UNBURNED))
    assert set(out) == {"dnbr", "offset_dnbr", "rdnbr", "rbr"}
    at = {k: float(v.values[1, 1]) for k, v in out.items()}
    # rdnbr and rbr use the offset dNBR: 0.45 - 0.05 = 0.40
    assert at == pytest.approx(
        {"dnbr": 0.45, "offset_dnbr": 0.40, "rdnbr": 0.80, "rbr": 0.40 / 1.251}, abs=1e-5
    )
    assert all(np.isnan(v.values[0, 0]) for v in out.values())


def test_compute_indices_reads_each_source_pixel_once():
    reads = []

    def read(block):
        reads.append(1)
        return block

    # One shared "download" feeds both inputs, as the pre-fire bands do.
    src = band(PRE).chunk(4)
    src = src.copy(data=src.data.map_blocks(read, dtype=F32, meta=np.empty((0, 0), F32)))
    out = compute_indices(src, src * 2 - 0.05, band(UNBURNED))
    for v in out.values():
        assert isinstance(v.data, np.ndarray)
        v.values
    assert len(reads) == 1, f"the source was read {len(reads)} times"


# ====================================================== 4. area_rows

SPECS = {
    "two": IndexSpec("dnbr", (0.5,), ("below", "above"), "test"),
    "three": IndexSpec("rbr", (0.1, 0.9), ("a", "b", "c"), "test"),
}
RASTERS = {
    "dnbr": band(np.array([[0.45, 0.55, nan], [0.2, 0.8, 9.0]], F32)),
    "rbr": band(np.array([[0.05, 0.5, nan], [0.5, 0.5, 9.0]], F32)),
}
PERIM = band(np.array([[True, True, True], [True, True, False]]))  # 5 pixels = 0.2 ha
KW = dict(fire_id="f", post_date="2025-02-06", scene_rank=1, specs=SPECS)


def test_area_rows_hand_computed():
    out = area_rows(RASTERS, PERIM, shifts=(0.0, -0.2), **KW)
    got = [tuple(r) for r in out[["index", "shift", "class_id", "class_name"]].itertuples(index=False)]
    expected_keys = [
        (name, shift, cid, cname)
        for name, classes in (("two", ("below", "above")), ("three", ("a", "b", "c")))
        for shift in (0.0, -0.2)
        for cid, cname in [*enumerate(classes), (NODATA_CLASS, NOT_MEASURED)]
    ]
    assert got == expected_keys
    pixels = [2, 2, 1,  1, 3, 1,  1, 3, 0, 1,  1, 3, 0, 1]  # -0.2: 0.5 -> 0.4 catches 0.45
    np.testing.assert_allclose(out["hectares"], np.array(pixels) * 0.04, atol=1e-12)
    np.testing.assert_allclose(out["fraction_of_perimeter"], np.array(pixels) / 5, atol=1e-12)


def test_area_rows_schema():
    out = area_rows(RASTERS, PERIM, shifts=(0.0,), **KW)
    assert tuple(out.columns) == FACT_SENSITIVITY_COLUMNS
    assert list(out.index) == list(range(len(out)))
    for col in ("scene_rank", "class_id"):
        assert out[col].dtype == np.int64, col
    for col in ("shift", "hectares", "fraction_of_perimeter"):
        assert out[col].dtype == np.float64, col


# ====================================================== 5. agreement_rows

def points_at(*pixels):
    xy = [Point(ORIGIN[0] + 20 * c + 10, ORIGIN[1] - 20 * r - 10) for r, c, _ in pixels]
    return gpd.GeoDataFrame({"DAMAGE": [lab for *_, lab in pixels]}, geometry=xy, crs=UTM)


#                    dnbr: 0.45          0.55          NaN           0.8
POINTS = points_at((0, 0, "no"), (0, 1, "yes"), (0, 2, "yes"), (1, 1, "no"), (1, 0, "skip"))
CW = {
    2: Crosswalk(("n", "y"), {"no": "n", "yes": "y"}, {0: "n", 1: "y"}, ("skip",)),
    3: Crosswalk(("n", "y"), {"no": "n", "yes": "y"}, {0: "n", 1: "y", 2: "y"}, ("skip",)),
}


def test_agreement_rows_hand_computed():
    out = agreement_rows(RASTERS, POINTS, CW, label_col="DAMAGE", shifts=(0.0, -0.2), **KW)
    assert tuple(out.columns) == FACT_AGREEMENT_COLUMNS
    assert list(zip(out["index"], out["shift"])) == [
        ("two", 0.0), ("two", -0.2), ("three", 0.0), ("three", -0.2)
    ]
    # "two" at -0.2: 0.45 becomes "above", so the first point is now wrong too.
    np.testing.assert_allclose(out["overall"], [2 / 3, 1 / 3, 2 / 3, 2 / 3])
    assert set(out["n_measurable"]) == {3}
    assert set(out["n_unmeasurable"]) == {1}
    assert set(out["n_excluded"]) == {1}


def test_agreement_rows_needs_a_crosswalk_per_class_count():
    with pytest.raises(ValueError, match="three"):
        agreement_rows(RASTERS, POINTS, {2: CW[2]}, label_col="DAMAGE", shifts=(0.0,), **KW)


# ====================================================== 6. the whole sweep

@pytest.fixture
def two_post_items(synthetic_scene):
    items = copy.deepcopy(synthetic_scene["items"])
    pre = {it["id"].split("_")[1]: it for it in items if "20241228" in it["id"]}
    for it in [i for i in items if "20250206" in i["id"]]:
        late = copy.deepcopy(it)
        late["id"] = late["id"].replace("20250206", "20250216")
        late["properties"]["datetime"] = late["properties"]["datetime"].replace("02-06", "02-16")
        late["properties"]["eo:cloud_cover"] = 5.0
        for b in ("nir08", "swir22"):
            late["assets"][b]["href"] = pre[late["id"].split("_")[1]]["assets"][b]["href"]
        items.append(late)
    return items


@pytest.fixture
def sweep_config(tmp_path, phase5_config, two_post_items):
    path = tmp_path / "two_post.json"
    path.write_text(json.dumps({"type": "FeatureCollection", "features": two_post_items}), encoding="utf-8")
    return replace(phase5_config, items=path)


RING = dict(inner_m=40, outer_m=200)
CONFIG_KEYS = ["index", "shift", "post_date"]


def test_sweep_covers_every_combination_and_loses_no_area(sweep_config, synthetic_scene):
    areas = sensitivity_sweep(sweep_config, **RING).areas
    assert tuple(areas.columns) == FACT_SENSITIVITY_COLUMNS
    assert list(areas.index) == list(range(len(areas)))
    assert not areas.duplicated([*CONFIG_KEYS, "class_id"]).any()

    groups = areas.groupby(CONFIG_KEYS)
    assert len(groups) == len(INDEX_SPECS) * len(SHIFTS) * 2
    totals = groups["hectares"].sum()
    assert totals.nunique() == 1 or np.ptp(totals) < 1e-9
    aoi_ha = synthetic_scene["aoi_utm"].area.sum() / 1e4
    assert totals.iloc[0] == pytest.approx(aoi_ha, rel=0.05)
    np.testing.assert_allclose(groups["fraction_of_perimeter"].sum(), 1.0)
    assert dict(zip(areas["scene_rank"], areas["post_date"])) == {1: "2025-02-06", 2: "2025-02-16"}


def test_sweep_anchor_equals_the_phase_5_run(sweep_config):
    report = pipeline.run(sweep_config).report
    areas = sensitivity_sweep(sweep_config, **RING).areas
    anchor = areas[
        (areas["index"] == "dnbr_effis") & (areas["shift"] == 0) & (areas["scene_rank"] == 1)
    ]
    got = dict(zip(anchor["class_id"], anchor["hectares"]))
    assert got == pytest.approx({**report.hectares, NODATA_CLASS: report.masked_ha})


def dominant(areas, rank):
    """Class name holding the most measured area, per index, at shift 0."""
    sub = areas[(areas["scene_rank"] == rank) & (areas["shift"] == 0) & (areas["class_id"] != NODATA_CLASS)]
    return sub.loc[sub.groupby("index")["hectares"].idxmax()].set_index("index")["class_name"].to_dict()


def test_sweep_offset_is_per_scene_and_feeds_the_relative_indices(sweep_config):
    res = sensitivity_sweep(sweep_config, **RING)
    assert res.offsets == pytest.approx({"2025-02-06": 1.2, "2025-02-16": 0.0}, abs=1e-5)
    assert res.agreement is None
    assert dominant(res.areas, 1) == {
        "dnbr_effis": "high", "dnbr": "high",
        "offset_dnbr": "unchanged", "rdnbr": "unchanged", "rbr": "unchanged",
    }
    assert set(dominant(res.areas, 2).values()) == {"unchanged", "unburned_or_regrowth"}


def test_sweep_reprojects_exclude(sweep_config, synthetic_scene):
    aoi = synthetic_scene["aoi_utm"]
    everything = aoi.buffer(1000).to_crs(4326)  # swallows the whole ring
    with pytest.raises(ValueError):
        sensitivity_sweep(sweep_config, exclude=everything, **RING)
    far_away = aoi.translate(50_000).to_crs(4326)
    res = sensitivity_sweep(sweep_config, exclude=far_away, **RING)
    assert res.offsets["2025-02-06"] == pytest.approx(1.2, abs=1e-5)


def test_sweep_with_points(sweep_config, synthetic_scene):
    pts = gpd.GeoDataFrame(
        {"DAMAGE": ["yes"] * 4},
        geometry=[Point(360210 + 20 * k, 3770210) for k in range(4)],  # checkerboard: 2 clear
        crs=UTM,
    ).to_crs(4326)
    labels, ref = ("n", "y"), {"yes": "y"}
    cws = {
        5: Crosswalk(labels, ref, {0: "n", 1: "n", 2: "n", 3: "n", 4: "y"}),
        4: Crosswalk(labels, ref, {0: "n", 1: "n", 2: "n", 3: "y"}),
    }
    agr = sensitivity_sweep(sweep_config, points=pts, crosswalks=cws, **RING).agreement
    assert tuple(agr.columns) == FACT_AGREEMENT_COLUMNS
    assert list(agr.index) == list(range(len(INDEX_SPECS) * len(SHIFTS) * 2))
    assert set(agr["n_measurable"]) == {2} and set(agr["n_unmeasurable"]) == {2}
    overall = agr.set_index(["index", "shift", "scene_rank"])["overall"]
    assert overall["dnbr", 0.0, 1] == 1.0
    assert overall["rbr", 0.0, 1] == 0.0
    assert overall["dnbr", 0.0, 2] == 0.0


def test_sweep_points_need_crosswalks_before_any_io(sweep_config):
    broken = replace(sweep_config, perimeter=Path("does_not_exist.geojson"))
    with pytest.raises(ValueError):
        sensitivity_sweep(broken, points=POINTS)


def test_sweep_writes_nothing_and_survives_parquet(sweep_config, tmp_path):
    areas = sensitivity_sweep(sweep_config, n_scenes=1, **RING).areas
    assert not sweep_config.out_dir.exists()
    path = write_parquet(areas, tmp_path / "fact_sensitivity.parquet")
    pd.testing.assert_frame_equal(pd.read_parquet(path), areas)
