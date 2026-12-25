"""Phase 10: download California's census tracts. LIVE: needs network (3 MB).

    python scripts/fetch_tracts.py

The Census Bureau has two versions. This is the "cartographic boundary" one
(cb_...), which is cut at the coastline. The TIGER/Line one (tl_...) can run
miles into the ocean, so a coastal tract's area, and its "% burned", would be wrong.

2024 vintage: the newest whose boundaries predate the January 2025 fires.
"""
from __future__ import annotations

import shutil
import urllib.request
from pathlib import Path

from burnsev.output import atomic_path
from burnsev.zones import load_zones

URL = "https://www2.census.gov/geo/tiger/GENZ2024/shp/cb_2024_06_tract_500k.zip"
OUT = Path(__file__).resolve().parents[1] / "data" / "cb_2024_06_tract_500k.zip"


def main() -> None:
    with urllib.request.urlopen(URL, timeout=120) as response, atomic_path(OUT) as tmp:
        with tmp.open("wb") as f:
            shutil.copyfileobj(response, f)
    zones = load_zones(OUT, "GEOID", name_col="NAMELSAD", zone_type="census_tract")
    print(f"wrote {OUT}: {len(zones):,} tracts, {zones.crs.name}")


if __name__ == "__main__":
    main()
