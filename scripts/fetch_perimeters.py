"""Phase 9: download the perimeters for configs/fires/. LIVE: needs network.

    python scripts/fetch_perimeters.py                  # all of them
    python scripts/fetch_perimeters.py franklin_2024    # only this one

franklin_2024 has no config: it is not a study fire. It burned next to Palisades a
month earlier, so Phase 11 cuts it out of the control ring.

Name the fire if you already have the others. The service revises perimeters, and
a changed file no longer matches the hash in provenance.json.

Same source as the Palisades perimeter (NIFC WFIGS), but selected by
UniqueFireIdentifier. A name matches many fires, and OBJECTID (used for
Palisades) can change when the service is rebuilt.
"""
from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request
from pathlib import Path

from burnsev.output import atomic_path

DATA = Path(__file__).resolve().parents[1] / "data"
SERVICE = (
    "https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/"
    "WFIGS_Interagency_Perimeters/FeatureServer/0/query"
)
# fire_id -> (UniqueFireIdentifier, GIS acres in the service on 2026-12-23)
FIRES = {
    "eaton_2025": ("2025-CALAC-009087", 14_021),
    "airport_2024": ("2024-CAORC-127883", 23_519),
    "park_2024": ("2024-CABTU-013761", 429_603),
    "franklin_2024": ("2024-CALAC-434928", 4_090),  # read on 2026-12-25
}


def fetch(unique_id: str) -> dict:
    query = urllib.parse.urlencode({
        "where": f"attr_UniqueFireIdentifier='{unique_id}'",
        "outFields": "poly_IncidentName,poly_GISAcres,attr_UniqueFireIdentifier",
        "outSR": 4326,
        "f": "geojson",
    })
    with urllib.request.urlopen(f"{SERVICE}?{query}", timeout=120) as response:
        return json.load(response)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("fires", nargs="*", metavar="FIRE", help=f"default: all of {', '.join(FIRES)}")
    names = p.parse_args().fires or list(FIRES)
    unknown = [name for name in names if name not in FIRES]
    if unknown:
        p.error(f"unknown fire {unknown[0]!r}, choose from {', '.join(FIRES)}")

    for fire_id in names:
        unique_id, expected = FIRES[fire_id]
        found = fetch(unique_id)
        features = found.get("features", [])
        if len(features) != 1:
            raise RuntimeError(
                f"{fire_id}: expected 1 perimeter for {unique_id}, got {len(features)}; "
                f"service said: {found.get('error')}"
            )
        acres = features[0]["properties"]["poly_GISAcres"]
        if abs(acres - expected) > 0.01 * expected:
            raise RuntimeError(f"{fire_id}: {acres:,.0f} acres, expected about {expected:,}")
        path = DATA / f"{fire_id}_perimeter.geojson"
        with atomic_path(path) as tmp:
            tmp.write_text(json.dumps(found), encoding="utf-8")
        print(f"wrote {path} ({acres:,.0f} acres)")


if __name__ == "__main__":
    main()
