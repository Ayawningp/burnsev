"""Phase 7: cut a small, committable DINS fixture out of the full download.

Live step (your machine). Download the CAL FIRE DINS damage-inspection
points that include the Palisades fire (GeoJSON / GeoPackage / shapefile),
then:

    python scripts/save_reference_fixture.py path/to/dins_download.gpkg

writes tests/fixtures/validate/palisades_dins_sample.geojson, which
tests/test_validate.py::test_real_dins_fixture_is_fully_crosswalked checks.

YOU WRITE the body of ``sample_fixture``: it is a GeoPandas exercise
(read, CRS, spatial filter, stratified sample). About 10 lines.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd

from burnsev.crs import CRSMismatchError, assert_crs

REPO = Path(__file__).resolve().parents[1]
PERIMETER = REPO / "data" / "palisades_perimeter.geojson"
OUT = REPO / "tests" / "fixtures" / "validate" / "palisades_dins_sample.geojson"
LABEL_COL = "DAMAGE"
PER_CLASS = 8  # points per DAMAGE category -> a few dozen in total
SEED = 7


def sample_fixture(dins: gpd.GeoDataFrame, perimeter: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Up to PER_CLASS points per DAMAGE category, inside the perimeter.

    Steps
    -----
    1. Both inputs must have a CRS (``assert_crs`` against the other's CRS
       AFTER you reproject one of them; which one, and why?).
    2. Keep only points inside the perimeter (``gpd.sjoin`` with
       ``predicate="within"``, or ``.within(perimeter.union_all())``).
       Watch for duplicated rows if the perimeter has several polygons.
    3. Stratify: ``groupby(LABEL_COL)`` then ``sample(n=min(len, PER_CLASS),
       random_state=SEED)``. Why stratify instead of sampling 40 at random?
       (Hint: how many "No Damage" points would a random 40 from a
       destroyed neighbourhood contain?)
    4. Keep only ``[LABEL_COL, "geometry"]``: DINS has addresses and
       parcel numbers you don't want in a public repo.
    5. Return it in EPSG:4326 (GeoJSON's only CRS, by spec).
    """

    #Both inputs must carry a CRS; never guess one
    if dins.crs is None:
        raise CRSMismatchError("DINS download has no CRS")
    if perimeter.crs is None:
        raise CRSMismatchError(f"{PERIMETER.name} has no CRS")

    #Reproject perimeter to match dins CRS
    perimeter_reprojected = perimeter.to_crs(dins.crs)
    assert_crs(dins, perimeter_reprojected.crs)

    #Keep only points inside the perimeter
    inside_mask = dins.within(perimeter_reprojected.union_all())
    inside_dins = dins[inside_mask]

    if inside_dins.empty:
        return inside_dins.to_crs("EPSG:4326")  # Return empty GeoDataFrame if no points are inside

    #Stratified sampling: shuffle once, then take up to PER_CLASS per category.
    #(groupby.apply drops the grouping column on pandas >= 3, so avoid it.)
    sampled_dins = (
        inside_dins.sample(frac=1, random_state=SEED)
        .groupby(LABEL_COL)
        .head(PER_CLASS)
        .sort_index()
    )

    #Keep only LABEL_COL and geometry
    sampled_dins = sampled_dins[[LABEL_COL, "geometry"]]
    return sampled_dins.to_crs("EPSG:4326")

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dins", type=Path, help="full DINS download")
    args = parser.parse_args()

    dins = gpd.read_file(args.dins)
    perimeter = gpd.read_file(PERIMETER)
    sample = sample_fixture(dins, perimeter)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    sample.to_file(OUT, driver="GeoJSON")
    print(f"wrote {len(sample)} points to {OUT.relative_to(REPO)}")
    print(sample[LABEL_COL].value_counts().to_string())


if __name__ == "__main__":
    main()
