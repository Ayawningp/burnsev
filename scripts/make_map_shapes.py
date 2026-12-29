"""Phase 12: one TopoJSON map per fire, for Power BI's Shape map. No network.

    python scripts/make_map_shapes.py

Reads the tracts, the perimeters and outputs/tables; writes
powerbi/maps/<fire_id>.topojson.

Each tract is cut to the fire. Shape map fills a whole shape with one color, and
the numbers describe only the part inside the perimeter: tract 9304 is 2 % Eaton
fire, so filling all 149,000 ha of it would show land that never burned.

For drawing only. Never compute areas from these files.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry.polygon import orient

from burnsev.crs import CRSMismatchError, assert_crs
from burnsev.output import atomic_path
from burnsev.zones import DISPLAY_CRS, EQUAL_AREA_CRS, load_zones

ROOT = Path(__file__).resolve().parents[1]
TRACTS = ROOT / "data" / "cb_2024_06_tract_500k.zip"
TABLES = ROOT / "outputs" / "tables"
OUT = ROOT / "powerbi" / "maps"
TOLERANCE_M = 20.0  # one pixel


def clip_zones(zones: gpd.GeoDataFrame, fire: gpd.GeoSeries) -> gpd.GeoDataFrame:
    """The part of each zone inside the fire, in EQUAL_AREA_CRS. Others are left out."""
    if zones.crs is None or fire.crs is None:
        raise CRSMismatchError("zones and fire both need a CRS")
    zones = zones.to_crs(EQUAL_AREA_CRS)
    shape = fire.to_crs(EQUAL_AREA_CRS).make_valid().union_all()
    zones = zones[zones.intersects(shape)].copy()
    zones["geometry"] = zones.geometry.intersection(shape)
    # Touching borders leave lines and points behind: keep the polygons only.
    parts = zones.explode(index_parts=False)
    parts = parts[parts.geom_type == "Polygon"]
    return parts.dissolve("zone_id", sort=False).reset_index()[["zone_id", "name", "geometry"]]


def check_areas(clipped: gpd.GeoDataFrame, expected_ha: Mapping[str, float],
                *, rel: float = 0.02, abs_ha: float = 1.0) -> None:
    """Raise unless every shape has the area its table rows add up to.

    Not exact: the table counts 20 m pixels, these are vector shapes.
    """
    assert_crs(clipped, EQUAL_AREA_CRS)
    got = dict(zip(clipped.zone_id, clipped.area / 10_000))
    for zone_id, want in expected_ha.items():
        have = got.get(zone_id, 0.0)
        if abs(have - want) > max(rel * want, abs_ha):
            raise ValueError(f"zone {zone_id}: shape is {have:.2f} ha, table says {want:.2f} ha")


def to_topojson(zones: gpd.GeoDataFrame) -> dict:
    """Zones as a TopoJSON dict, one arc per ring, properties zone_id and name.

    Shells run clockwise, the opposite of GeoJSON: d3, which draws TopoJSON,
    would otherwise fill everything outside the shape.
    """
    assert_crs(zones, DISPLAY_CRS)
    arcs: list = []

    def ring(coords) -> list[int]:
        arcs.append([[round(x, 6), round(y, 6)] for x, y in coords])
        return [len(arcs) - 1]

    geometries = []
    for zone_id, name, geom in zip(zones.zone_id, zones.name, zones.geometry):
        polygons = [orient(p, sign=-1.0) for p in getattr(geom, "geoms", [geom])]
        rings = [[ring(r.coords) for r in (p.exterior, *p.interiors)] for p in polygons]
        single = len(rings) == 1
        geometries.append({
            "type": "Polygon" if single else "MultiPolygon",
            "arcs": rings[0] if single else rings,
            "properties": {"zone_id": zone_id, "name": name},
        })
    return {"type": "Topology", "arcs": arcs,
            "objects": {"zones": {"type": "GeometryCollection", "geometries": geometries}}}


def main() -> None:
    tracts = load_zones(TRACTS, "GEOID", name_col="NAMELSAD", zone_type="census_tract")
    facts = pd.read_parquet(TABLES / "fact_class_area.parquet")
    facts = facts[facts.zone_id != "perimeter"]
    facts["total_ha"] = facts.hectares + facts.masked_hectares

    for fire_id, rows in facts.groupby("fire_id"):
        expected = rows.groupby("zone_id").total_ha.sum()
        fire = gpd.read_file(ROOT / "data" / f"{fire_id}_perimeter.geojson").geometry
        shapes = clip_zones(tracts[tracts.zone_id.isin(expected.index)], fire)
        check_areas(shapes, expected)

        shapes["geometry"] = shapes.geometry.simplify_coverage(TOLERANCE_M)
        shapes = shapes[~shapes.is_empty]
        path = OUT / f"{fire_id}.topojson"
        with atomic_path(path) as tmp:
            tmp.write_text(json.dumps(to_topojson(shapes.to_crs(DISPLAY_CRS))), encoding="utf-8")
        print(f"{path.name}: {len(shapes)} of {len(expected)} tracts, {path.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
