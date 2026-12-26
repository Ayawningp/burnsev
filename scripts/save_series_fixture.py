"""Phase 11: save a few months of real Palisades items as a test fixture. LIVE: needs network.

    python scripts/save_series_fixture.py

Run once, after search_series works, and commit the file. It is metadata only: the
test that uses it builds the lazy series and never reads a pixel. Keeps just the
three bands' assets and the properties we use, so the file stays small.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from burnsev.config import load_config
from burnsev.load import BANDS
from burnsev.pipeline import read_perimeter
from burnsev.recovery import conversions_by_date
from burnsev.stac import search_series

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "tests" / "fixtures" / "stac" / "palisades_series.json"
START, END = date(2025, 2, 1), date(2025, 4, 30)
KEEP_PROPERTIES = ("datetime", "eo:cloud_cover", "proj:epsg", "proj:code", "s2:processing_baseline")


def slim(item: dict) -> dict:
    return {**item, "links": [],
            "assets": {band: item["assets"][band] for band in BANDS},
            "properties": {k: v for k, v in item["properties"].items() if k in KEEP_PROPERTIES}}


def main() -> None:
    config = load_config(REPO / "configs" / "palisades.toml")
    aoi, _ = read_perimeter(config.perimeter, config.crs)
    items = [slim(item) for item in search_series(aoi, START, END)]
    OUT.write_text(json.dumps({"type": "FeatureCollection", "features": items}, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(items)} items to {OUT}")
    print("conversions (scale, offset) in use:", set(conversions_by_date(items, "nir08").values()))


if __name__ == "__main__":
    main()
