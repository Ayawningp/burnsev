"""Phase 10: "exact" against "centre" on one real fire. Reads saved outputs, no network.

    python scripts/compare_zone_methods.py configs/palisades.toml
    python scripts/compare_zone_methods.py configs/fires/eaton_2025.toml

Prints hectares inside the perimeter per tract and method. Write the size of the difference
in the issue, and look at WHICH tracts it is large for.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from burnsev.config import load_config
from burnsev.pipeline import OUTPUT_NAMES, read_perimeter
from burnsev.severity import class_areas, perimeter_mask
from burnsev.validate import open_classes
from burnsev.zones import METHODS, load_zones, zonal_class_areas

TRACTS = Path(__file__).resolve().parents[1] / "data" / "cb_2024_06_tract_500k.zip"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("config", type=Path)
    p.add_argument("--zones", type=Path, default=TRACTS)
    p.add_argument("--zone-id", default="GEOID")
    args = p.parse_args()

    config = load_config(args.config)
    classes = open_classes(config.out_dir / config.name / OUTPUT_NAMES["severity"])
    _, perimeter = read_perimeter(config.perimeter, config.crs)
    within = perimeter_mask(perimeter, classes)

    zones = load_zones(args.zones, args.zone_id)
    touches = zones.intersects(perimeter.to_crs(zones.crs).union_all())
    zones = zones[touches].to_crs(config.crs)

    totals = {}
    for method in METHODS:
        start = time.perf_counter()
        rows = zonal_class_areas(classes, zones, within=within, method=method)
        print(f"{method}: {time.perf_counter() - start:.2f} s")
        totals[method] = rows.groupby("zone_id")[["hectares", "masked_hectares"]].sum().sum(axis=1)

    table = pd.DataFrame(totals).fillna(0.0)
    table["diff_ha"] = table["centre"] - table["exact"]
    table["diff_%"] = 100 * table["diff_ha"] / table["exact"]
    table["%_of_zone"] = 100 * table["exact"] / zones.set_index("zone_id")["area_ha"]
    print(table.sort_values("exact", ascending=False).round(2).to_string())

    fire = class_areas(classes, within, n_classes=len(config.thresholds) + 1).perimeter_ha
    print(f"\nwhole fire {fire:,.2f} ha, in zones: "
          + ", ".join(f"{m} {table[m].sum():,.2f} ha" for m in METHODS))


if __name__ == "__main__":
    main()
