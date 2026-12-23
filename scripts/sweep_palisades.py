"""Phase 8 live run: index / threshold / scene sensitivity (your machine). LIVE: needs network.

    python scripts/sweep_palisades.py                 # areas only
    python scripts/sweep_palisades.py --dins data/dins_download.gpkg   # + agreement

Writes outputs/tables/fact_sensitivity.parquet and, with --dins,
fact_sensitivity_agreement.parquet.

Unburned reference: a 200-2200 m ring minus the built-up (WUI) blocks in it.
data/palisades_wui2020*.gpkg can't be used for that: they only hold blocks
touching the perimeter. So this cuts the ring's own blocks from the statewide
SILVIS file. Without that file, pass --no-exclude and say so in the write-up.

Look at the ring on a map once. It should not contain another recent burn
(check the Franklin Fire, Malibu, December 2024) or irrigated land.

This script only wires things together; the logic is in burnsev.sensitivity.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import geopandas as gpd
import odc.stac
import pandas as pd

from burnsev.config import load_config
from burnsev.indices import unburned_buffer
from burnsev.pipeline import read_perimeter
from burnsev.sensitivity import NOT_MEASURED, sensitivity_sweep
from burnsev.validate import (
    clip_to_perimeter,
    load_crosswalk,
    load_reference,
    select_incident,
    write_parquet,
)

REPO = Path(__file__).resolve().parents[1]
SILVIS = REPO / "data" / "CA_wui_block_1990_2020_change_v4" / "CA_wui_block_1990_2020_change_v4.shp"
WUI_2020_COL = "WUICLASS_2"  # = 2020; see scripts/clip_wui.py
URBAN_TYPES = ("Interface", "Intermix")  # as in scripts/clip_wui.py
INNER_M, OUTER_M = 200.0, 2200.0  # the ring of scripts/dNBR_in_vs_out.py


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, default=REPO / "configs" / "palisades.toml")
    p.add_argument("--wui", type=Path, default=SILVIS)
    p.add_argument("--no-exclude", action="store_true", help="keep built-up land in the reference ring")
    p.add_argument("--dins", type=Path, default=None, help="DINS points: adds the agreement table")
    p.add_argument("--incident", default="Palisades")
    p.add_argument("--out-dir", type=Path, default=REPO / "outputs" / "tables")
    return p.parse_args()


def built_up_in_ring(wui: Path, perimeter: gpd.GeoSeries) -> gpd.GeoDataFrame:
    ring = gpd.GeoDataFrame(geometry=unburned_buffer(perimeter, INNER_M, OUTER_M))
    blocks = clip_to_perimeter(wui, ring, columns=[WUI_2020_COL])
    wui_type = blocks[WUI_2020_COL].str.rsplit("_", n=1).str[-1]
    urban = blocks[wui_type.isin(URBAN_TYPES)]
    kept = unburned_buffer(perimeter, INNER_M, OUTER_M, exclude=urban.to_crs(perimeter.crs))
    print(f"reference ring: {ring.area.sum() / 1e4:,.0f} ha, "
          f"{kept.area.sum() / 1e4:,.0f} ha after removing {len(urban)} built-up blocks")
    return urban


def print_high_class(areas: pd.DataFrame) -> None:
    """Share of MEASURED area in class "high": comparable across cloud cover."""
    keys = ["index", "shift", "post_date"]
    measured = areas[areas["class_name"] != NOT_MEASURED].groupby(keys, sort=False)["hectares"].sum()
    high = areas[areas["class_name"] == "high"].set_index(keys)["hectares"]
    print("\nshare of measured area in class 'high' (columns: post date, threshold shift)")
    print((high / measured).unstack(["post_date", "shift"]).round(3).to_string())


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    odc.stac.configure_rio(cloud_defaults=True, aws={"aws_unsigned": True})

    config = load_config(args.config)
    _, perimeter = read_perimeter(config.perimeter, config.crs)
    exclude = None if args.no_exclude else built_up_in_ring(args.wui, perimeter)

    points = crosswalks = None
    if args.dins is not None:
        crosswalks = {
            5: load_crosswalk(REPO / "configs" / "crosswalk_dins.toml", n_classes=5),
            4: load_crosswalk(REPO / "configs" / "crosswalk_dins_parks.toml", n_classes=4),
        }
        points = select_incident(
            load_reference(args.dins, "DAMAGE"), gpd.read_file(config.perimeter), name=args.incident
        )

    result = sensitivity_sweep(
        config, inner_m=INNER_M, outer_m=OUTER_M, exclude=exclude,
        points=points, crosswalks=crosswalks,
    )

    for post_date, offset in result.offsets.items():
        print(f"unburned dNBR offset for {post_date}: {offset:+.4f}")
    print_high_class(result.areas)

    out = write_parquet(result.areas, args.out_dir / "fact_sensitivity.parquet")
    print(f"\nwrote {out} ({len(result.areas)} rows)")
    if result.agreement is not None:
        print("\noverall agreement with DINS")
        print(result.agreement.pivot(index="index", columns=["post_date", "shift"], values="overall")
              .round(3).to_string())
        out = write_parquet(result.agreement, args.out_dir / "fact_sensitivity_agreement.parquet")
        print(f"wrote {out} ({len(result.agreement)} rows)")
    print(f"{time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
