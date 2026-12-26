"""Phase 11 live run: recovery curves for one or more fires. LIVE: needs network.

First, so that the severity rasters and the dimension tables exist:

    burnsev batch configs/palisades.toml configs/fires/eaton_2025.toml ... --zones data/cb_2024_06_tract_500k.zip

Then start small, and only then the full series:

    python scripts/recovery_series.py configs/palisades.toml --end 2025-04-30
    python scripts/recovery_series.py configs/palisades.toml configs/fires/eaton_2025.toml --zones data/cb_2024_06_tract_500k.zip

Writes outputs/tables/fact_recovery.parquet, holding exactly the fires given.
Finished months are kept in outputs/<fire>/recovery/, so if it stops, run it again.
After changing code in recovery.py, add --fresh.

The control ring: as in scripts/sweep_palisades.py, built-up blocks are cut out
if the statewide SILVIS file is there. For Palisades, check that the ring doesn't
contain the Franklin Fire (Malibu, December 2024). Land that is itself
recovering is not a control. If it does, pass its outline with --exclude.

This script only wires things together; the logic is in burnsev.recovery.
"""
from __future__ import annotations

import argparse
import logging
import time
from datetime import date
from pathlib import Path

import geopandas as gpd
import odc.stac
import pandas as pd
import psutil
from sweep_palisades import SILVIS, built_up_in_ring

from burnsev.config import load_config
from burnsev.export import WHOLE_FIRE_ZONE
from burnsev.pipeline import read_perimeter
from burnsev.recovery import SERIES_CHUNKS, SERIES_MAX_CLOUD, run_recovery, write_fact_recovery
from burnsev.zones import load_zones

REPO = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("configs", type=Path, nargs="+")
    p.add_argument("--start", type=date.fromisoformat, help="default: start of the config's post_window")
    p.add_argument("--end", type=date.fromisoformat, default=date.today())
    p.add_argument("--max-cloud", type=float, default=SERIES_MAX_CLOUD, help="percent, per tile")
    p.add_argument("--chunk", type=int, help="x and y chunk size, for timing")
    p.add_argument("--zones", type=Path, help="tract file, the one given to `burnsev batch`")
    p.add_argument("--exclude", type=Path, help="polygons that can't be control land")
    p.add_argument("--no-built-up", action="store_true", help="keep built-up land in the control ring")
    p.add_argument("--fresh", action="store_true", help="compute finished months again")
    p.add_argument("--out-dir", type=Path, default=REPO / "outputs" / "tables")
    return p.parse_args()


def not_control(args: argparse.Namespace, config) -> gpd.GeoDataFrame | None:
    """Everything to cut out of the control ring, in the fire's CRS."""
    layers = []
    if not args.no_built_up:
        if not SILVIS.exists():
            raise SystemExit(f"{SILVIS} is missing. Pass --no-built-up, and say so in the write-up.")
        _, perimeter = read_perimeter(config.perimeter, config.crs)
        layers.append(built_up_in_ring(SILVIS, perimeter))
    if args.exclude is not None:
        layers.append(gpd.read_file(args.exclude))
    if not layers:
        return None
    return gpd.GeoDataFrame(geometry=pd.concat([g.geometry.to_crs(config.crs) for g in layers],
                                               ignore_index=True), crs=config.crs)


def peak_memory_mb() -> float:
    info = psutil.Process().memory_info()
    return getattr(info, "peak_wset", info.rss) / 1e6  # peak_wset is Windows only


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    odc.stac.configure_rio(cloud_defaults=True, aws={"aws_unsigned": True})
    zones = None if args.zones is None else load_zones(args.zones, "GEOID", name_col="NAMELSAD",
                                                       zone_type="census_tract")
    chunks = SERIES_CHUNKS if args.chunk is None else {"time": 1, "x": args.chunk, "y": args.chunk}

    facts = []
    for path in args.configs:
        config = load_config(path)
        t0 = time.perf_counter()
        fact = run_recovery(config, args.start or config.post_window[0], args.end, zones=zones,
                            exclude=not_control(args, config), max_cloud=args.max_cloud,
                            chunks=chunks, overwrite=args.fresh)
        print(f"\n{config.name}: {time.perf_counter() - t0:.0f} s, chunks {chunks}, "
              f"peak memory so far {peak_memory_mb():,.0f} MB")
        whole = fact[fact["zone_id"] == WHOLE_FIRE_ZONE]
        for column in ("valid_fraction", "recovery", "recovery_adjusted"):
            print(f"\n{column} (columns: severity class)")
            print(whole.pivot(index="month", columns="class_id", values=column).round(2).to_string())
        facts.append(fact)

    out = write_fact_recovery(pd.concat(facts, ignore_index=True), args.out_dir)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
