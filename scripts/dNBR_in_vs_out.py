"""Phase 4 sanity plot: dNBR inside the fire perimeter vs. a ring outside it. LIVE: needs network.

    python scripts/dNBR_in_vs_out.py [perimeter.geojson] [out.png]

The perimeter defaults to data/palisades_perimeter.geojson (gitignored), the
NIFC WFIGS final perimeter, fetched with:

    curl -G "https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/WFIGS_Interagency_Perimeters/FeatureServer/0/query" \
         --data-urlencode "where=OBJECTID=36398" --data-urlencode "outSR=4326" \
         --data-urlencode "f=geojson" -o data/palisades_perimeter.geojson

Any vector file geopandas can read works. The plot goes to
outputs/dnbr_in_vs_out.png. Inside should sit well above 0.1; the ring should be centred near
0. If the two histograms overlap, something upstream is wrong (scene timing,
masking, scaling, or the perimeter itself).
"""
import sys
from datetime import date
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import odc.stac

from burnsev.clean import clean_pair, read_scale_offset
from burnsev.compare import Samples, buffer_aoi, dnbr_samples, reference_ring
from burnsev.load import TARGET_CRS, load_bands
from burnsev.severity import EFFIS_THRESHOLDS, NIR, SWIR2, dnbr, perimeter_mask
from burnsev.stac import load_items, select_scenes

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "stac" / "palisades_search.json"
DEFAULT_PERIMETER = ROOT / "data" / "palisades_perimeter.geojson"
DEFAULT_OUTPUT = ROOT / "outputs" / "dnbr_in_vs_out.png"
FIRE_START, FIRE_END = date(2025, 1, 7), date(2025, 1, 31)
GAP_M, RING_M = 200.0, 2000.0  # skip the fuzzy edge, then 2 km of reference land
MARGIN_M = 500.0  # extra load area beyond the ring so it isn't clipped by the grid


def load_dnbr_samples(perim_path: Path) -> Samples:
    """Perimeter file -> scenes -> clean pair -> dNBR -> inside/outside samples."""
    odc.stac.configure_rio(cloud_defaults=True, aws={"aws_unsigned": True})

    # Perimeter, and a load area big enough to hold the reference ring.
    perimeter = gpd.read_file(perim_path).geometry
    perimeter_utm = perimeter.to_crs(TARGET_CRS)
    aoi = buffer_aoi(perimeter.to_crs("EPSG:4326"), GAP_M + RING_M + MARGIN_M)
    aoi = gpd.GeoSeries([aoi.union_all()], crs="EPSG:4326")

    # Scenes -> lazy load -> clean reflectance -> dNBR.
    pre_items, post_items = select_scenes(load_items(FIXTURE), aoi, FIRE_START, FIRE_END)
    ds = load_bands(pre_items + post_items, aoi)
    scale_offset = {band: read_scale_offset(pre_items[0], band) for band in (NIR, SWIR2)}
    pair = clean_pair(ds.isel(time=0), ds.isel(time=-1), scale_offset)
    d = dnbr(pair.pre, pair.post)

    # Rasterize both sides onto the dNBR grid and pull the values.
    ring_utm = reference_ring(perimeter_utm, RING_M, gap_m=GAP_M)
    return dnbr_samples(d, perimeter_mask(perimeter_utm, d), perimeter_mask(ring_utm, d))


def print_statistics(s: Samples) -> None:
    """One line per side: pixel count, valid fraction, median dNBR."""
    for name, vals, frac in (
        ("inside", s.inside, s.inside_valid_fraction),
        ("outside", s.outside, s.outside_valid_fraction),
    ):
        print(f"{name:7s} n={vals.size:>8}  valid={frac:.0%}  median dNBR={np.median(vals):+.3f}")


def plot_comparison(s: Samples, out_png: Path) -> None:
    """Overlaid, density-normalised histograms with the EFFIS class breaks."""
    bins = np.linspace(-0.5, 1.3, 91)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(s.outside, bins=bins, density=True, alpha=0.6, color="tab:blue",
            label=f"outside ring ({RING_M / 1000:g} km, n={s.outside.size:,})")
    ax.hist(s.inside, bins=bins, density=True, alpha=0.6, color="tab:red",
            label=f"inside perimeter (n={s.inside.size:,})")
    for t in EFFIS_THRESHOLDS:
        ax.axvline(t, color="0.4", lw=0.8, ls="--")
    ax.set(xlabel="dNBR (NBR_pre - NBR_post)", ylabel="density",
           title="dNBR inside vs. outside the fire perimeter")
    ax.legend()
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    print("saved", out_png)
    plt.show()


def main() -> None:
    perim_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PERIMETER
    out_png = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_OUTPUT
    if not perim_path.exists():
        sys.exit(f"perimeter file not found: {perim_path} (see the docstring for how to fetch it)")

    samples = load_dnbr_samples(perim_path)
    print_statistics(samples)
    plot_comparison(samples, out_png)


if __name__ == "__main__":
    main()
