"""Phase 7 live run: Palisades severity vs CAL FIRE DINS (your machine).

    python scripts/validate_palisades.py
    python scripts/validate_palisades.py --urban data/urban_areas.gpkg   # adds urban/wildland split

Reads the statewide DINS download, keeps the Palisades points inside the
perimeter, samples outputs/palisades/severity.tif, prints the accuracy
report and writes outputs/tables/fact_confusion.parquet (a Phase 12 input).

This script only wires things together. All the logic lives in
burnsev.validate, where the tests can reach it.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import geopandas as gpd
import pandas as pd

from burnsev.validate import (
    AccuracyReport,
    fact_table,
    flag_within,
    load_crosswalk,
    load_reference,
    open_classes,
    select_incident,
    validate_points,
    write_parquet,
)

REPO = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dins", type=Path, default=REPO / "data" / "dins_download.gpkg")
    p.add_argument("--perimeter", type=Path, default=REPO / "data" / "palisades_perimeter.geojson")
    p.add_argument("--severity", type=Path, default=REPO / "outputs" / "palisades" / "severity.tif")
    p.add_argument("--crosswalk", type=Path, default=REPO / "configs" / "crosswalk_dins.toml")
    p.add_argument("--urban", type=Path, default=None, help="optional urban-area polygons")
    p.add_argument("--incident", default="Palisades")
    p.add_argument("--fire-id", default="palisades")
    p.add_argument("--out", type=Path, default=REPO / "outputs" / "tables" / "fact_confusion.parquet")
    return p.parse_args()


def print_report(name: str, rep: AccuracyReport) -> None:
    total = rep.n_measurable + rep.n_unmeasurable + rep.n_excluded
    print(f"\n=== {name}: {total} points ===")
    print(f"measurable {rep.n_measurable} | unmeasurable {rep.n_unmeasurable} | excluded {rep.n_excluded}")
    print(rep.matrix.to_string())
    print(f"overall accuracy {rep.overall:.3f}")
    print(pd.DataFrame({"producer's": rep.producers, "user's": rep.users}).round(3).to_string())


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()

    crosswalk = load_crosswalk(args.crosswalk)
    dins = load_reference(args.dins, "DAMAGE")
    perimeter = gpd.read_file(args.perimeter)
    points = select_incident(dins, perimeter, name=args.incident)

    # How much did each filter remove? Large numbers here deserve a look on a map.
    named = int((dins["INCIDENTNAME"] == args.incident).sum())
    print(f"DINS: {len(dins)} points statewide, {named} named {args.incident!r}, "
          f"{len(points)} named AND inside the perimeter ({named - len(points)} named but outside)")
    print(points["DAMAGE"].value_counts().to_string())

    classes = open_classes(args.severity)

    groups = None
    if args.urban is not None:
        urban = gpd.read_file(args.urban).to_crs(points.crs)  # reprojecting is the caller's decision
        groups = flag_within(points, urban).map({True: "urban", False: "wildland"})

    reports = validate_points(points, classes, crosswalk, label_col="DAMAGE", groups=groups)
    for name, rep in reports.items():
        print_report(name, rep)

    # Gate from the issue: nothing lost between selection and the report.
    rep = reports["all"]
    assert rep.n_measurable + rep.n_unmeasurable + rep.n_excluded == len(points)

    fact = fact_table(reports, fire_id=args.fire_id, reference_source="dins")
    write_parquet(fact, args.out)
    print(f"\nwrote {args.out} ({len(fact)} rows) in {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
