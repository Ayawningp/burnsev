"""Phase 11: does another burn sit in a fire's control ring? No network.

    python scripts/fetch_perimeters.py franklin_2024
    python scripts/check_control_ring.py configs/palisades.toml data/franklin_2024_perimeter.geojson

Prints the overlap in hectares and saves a map, outputs/<fire>/control_ring.png.
The ring is the one scripts/recovery_series.py uses, built-up blocks cut out.

If they overlap, pass the same file to recovery_series.py with --exclude.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from sweep_palisades import SILVIS, built_up_in_ring

from burnsev.config import load_config
from burnsev.indices import overlap_ha, unburned_buffer
from burnsev.pipeline import read_perimeter
from burnsev.recovery import CONTROL_INNER_M, CONTROL_OUTER_M


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("config", type=Path)
    p.add_argument("other", type=Path, help="perimeter of the other burn")
    p.add_argument("--no-built-up", action="store_true", help="keep built-up land, as in recovery_series.py")
    args = p.parse_args()

    config = load_config(args.config)
    _, fire = read_perimeter(config.perimeter, config.crs)
    _, other = read_perimeter(args.other, config.crs)
    built_up = None if args.no_built_up else built_up_in_ring(SILVIS, fire).to_crs(config.crs)
    ring = unburned_buffer(fire, CONTROL_INNER_M, CONTROL_OUTER_M, exclude=built_up)

    ring_ha, in_ring = ring.area.sum() / 1e4, overlap_ha(ring, other)
    print(f"control ring: {ring_ha:,.0f} ha (sea included, so the share of LAND is higher)")
    print(f"  burned by {args.other.stem}: {in_ring:,.1f} ha ({in_ring / ring_ha:.1%})")
    print(f"{config.name} itself: {overlap_ha(fire, other):,.1f} ha burned in both fires")

    fig, ax = plt.subplots(figsize=(9, 6))
    ring.plot(ax=ax, color="tab:blue", alpha=0.4)
    fire.plot(ax=ax, color="tab:red", alpha=0.5)
    other.plot(ax=ax, facecolor="none", edgecolor="black", hatch="///")
    for colour, label in (("tab:blue", "control ring"), ("tab:red", config.name), ("black", args.other.stem)):
        ax.plot([], [], color=colour, lw=6, label=label)
    ax.legend()
    ax.set(title=f"Control ring of {config.name}", xlabel=f"easting (m), {config.crs}", ylabel="northing (m)")
    out = Path(config.out_dir) / config.name / "control_ring.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
