"""Phase 7: cut the statewide SILVIS WUI 2020 blocks down to one fire (your machine).

    python scripts/clip_wui.py
    python scripts/validate_palisades.py --urban data/palisades_wui2020_interface.gpkg

Reads only the blocks around the perimeter from the 1.5 GB shapefile and
writes two small GeoPackages next to it in data/ (gitignored):

    palisades_wui2020.gpkg            every block touching the perimeter, all classes
    palisades_wui2020_interface.gpkg  only the WUI blocks, for --urban

All the logic is in burnsev.validate.clip_to_perimeter.
"""
from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import geopandas as gpd

from burnsev.output import atomic_path
from burnsev.validate import clip_to_perimeter

REPO = Path(__file__).resolve().parents[1]
SILVIS = REPO / "data" / "CA_wui_block_1990_2020_change_v4" / "CA_wui_block_1990_2020_change_v4.shp"

# Shapefile column names are cut to 10 characters, so the year suffixes in
# the SILVIS names were truncated. Going by the WUIFLAGxxx column beside each:
#   WUICLASS19 = 1990, WUICLASS20 = 2000 (NOT 2020), WUICLASS_1 = 2010, WUICLASS_2 = 2020
WUI_2020_COL = "WUICLASS_2"
CLASS_COL = "wui_class_2020"  # the name everything downstream uses

# SILVIS labels are "<density>_<vegetation>", e.g. "High_Dens_Interface".
# The part after the last "_" is the WUI type.
URBAN_TYPES = ("Interface", "Intermix")  # your call: Interface only is the stricter "urban"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--wui", type=Path, default=SILVIS)
    p.add_argument("--perimeter", type=Path, default=REPO / "data" / "palisades_perimeter.geojson")
    p.add_argument("--out", type=Path, default=REPO / "data" / "palisades_wui2020.gpkg")
    return p.parse_args()


def write_gpkg(gdf: gpd.GeoDataFrame, path: Path) -> None:
    # Name the layer explicitly: GDAL otherwise takes it from the filename,
    # and atomic_path's temporary name has characters a GPKG layer can't.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The filename extension should be 'gpkg'")
        with atomic_path(path) as tmp:
            gdf.to_file(tmp, driver="GPKG", layer=path.stem)


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()

    perimeter = gpd.read_file(args.perimeter)
    blocks = clip_to_perimeter(
        args.wui, perimeter, columns=["BLK20", WUI_2020_COL], rename={WUI_2020_COL: CLASS_COL}
    )
    print(f"{len(blocks)} blocks touch the perimeter ({time.perf_counter() - t0:.1f} s), CRS {blocks.crs.name}")
    print(blocks[CLASS_COL].value_counts().to_string())

    wui_type = blocks[CLASS_COL].str.rsplit("_", n=1).str[-1]
    urban = blocks[wui_type.isin(URBAN_TYPES)]
    print(f"\n{len(urban)} of them are {' or '.join(URBAN_TYPES)}")

    interface_out = args.out.with_name(args.out.stem + "_interface.gpkg")
    write_gpkg(blocks, args.out)
    write_gpkg(urban, interface_out)
    print(f"wrote {args.out.name} and {interface_out.name} in {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
