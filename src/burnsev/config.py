"""Phase 5: run configuration.

Everything that changes from one fire to the next lives in a ``FireConfig``:
never in an edited constant. A config comes from one of two places:

* the built-in registry ``FIRES`` (``burnsev --fire palisades``), or
* a TOML file (``burnsev --config myfire.toml``) read by ``load_config``.

Example TOML (relative paths are relative to the TOML file, not to the
directory you happen to run from)::

    name = "palisades"
    perimeter = "../data/palisades_perimeter.geojson"
    fire_start = 2025-01-07              # TOML date: no quotes
    fire_end = 2025-01-31
    pre_window = [2024-12-01, 2025-01-06]
    post_window = [2025-02-01, 2025-02-28]

    # optional, defaults shown in FireConfig
    # items = "saved_search.json"        # saved STAC FeatureCollection; omit for a live search
    # out_dir = "outputs"
    # max_cloud = 20.0
    # thresholds = [0.100, 0.270, 0.440, 0.660]
    # keep = [4, 5]
    # crs = "EPSG:32611"
    # resolution = 20

What is done for you vs. what you write
---------------------------------------
* Done: ``FireConfig``, ``FIRES``, ``REQUIRED_KEYS``, ``OPTIONAL_KEYS``.
* YOU WRITE: ``load_config``.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

from burnsev.clean import KEEP
from burnsev.load import RESOLUTION, TARGET_CRS
from burnsev.severity import EFFIS_THRESHOLDS


@dataclass(frozen=True)
class FireConfig:
    """Everything one run needs. Frozen: build a changed copy with
    ``dataclasses.replace(cfg, out_dir=...)`` instead of mutating.

    pre_window, post_window : (start, end) dates, inclusive
        Live-search windows for Phase 1 (one search per window).
    items : Path or None
        A saved STAC FeatureCollection to select from instead of searching.
        The tests use this to run the whole pipeline offline.
    out_dir : Path
        Outputs go to ``out_dir / name``.
    """

    name: str
    perimeter: Path
    fire_start: date
    fire_end: date
    pre_window: tuple[date, date]
    post_window: tuple[date, date]
    out_dir: Path = Path("outputs")
    items: Path | None = None
    max_cloud: float = 20.0
    thresholds: tuple[float, ...] = EFFIS_THRESHOLDS
    keep: tuple[int, ...] = KEEP
    crs: str = TARGET_CRS
    resolution: float = RESOLUTION


# Paths here are relative to the current directory: run from the repo root.
FIRES: dict[str, FireConfig] = {
    "palisades": FireConfig(
        name="palisades",
        perimeter=Path("data/palisades_perimeter.geojson"),
        fire_start=date(2025, 1, 7),
        fire_end=date(2025, 1, 31),
        pre_window=(date(2024, 12, 1), date(2025, 1, 6)),
        post_window=(date(2025, 2, 1), date(2025, 2, 28)),  # initial assessment
    ),
}

REQUIRED_KEYS = ("name", "perimeter", "fire_start", "fire_end", "pre_window", "post_window")
OPTIONAL_KEYS = ("items", "out_dir", "max_cloud", "thresholds", "keep", "crs", "resolution")


# --------------------------------------------------------------------------
# YOU WRITE: TOML file -> FireConfig
# --------------------------------------------------------------------------

def load_config(path: str | Path) -> FireConfig:
    """Read a TOML run configuration into a ``FireConfig``.

    Rules (the tests check each one)
    --------------------------------
    1. ``path`` does not exist -> ``FileNotFoundError`` naming it.
    2. A key in neither ``REQUIRED_KEYS`` nor ``OPTIONAL_KEYS`` ->
       ``ValueError`` naming it. (A typo like ``thresholdz`` that is
       silently ignored means a run with the default thresholds that you
       believe used yours.)
    3. A missing required key -> ``ValueError`` naming it.
    4. ``fire_start``, ``fire_end`` and both window ends must be TOML dates
       (``2025-01-07``, no quotes). A quoted string or a date-time ->
       ``ValueError``.
    5. ``fire_start <= fire_end``; each window has exactly two dates with
       start <= end; ``pre_window`` ends before ``fire_start``;
       ``post_window`` starts after ``fire_end``. Else ``ValueError``.
    6. Path keys (``perimeter``, ``items``, ``out_dir``): a relative path is
       joined to the TOML file's directory; an absolute path is kept.
    7. Lists become tuples (``thresholds`` of floats, ``keep`` of ints,
       windows of dates); ``resolution`` and ``max_cloud`` become floats.
       Optional keys you leave out keep the ``FireConfig`` defaults.

    Hints
    -----
    * ``tomllib`` is in the standard library (3.11+). Open the file in
      binary mode: ``tomllib.load(f)`` wants ``"rb"``.
    * TOML parses ``2025-01-07`` to ``datetime.date`` and
      ``2025-01-07T10:00:00`` to ``datetime.datetime``. Careful:
      ``datetime`` is a subclass of ``date``, so ``isinstance(v, date)``
      is True for both. How do you tell them apart?
    * Build a plain dict of keyword arguments, then ``FireConfig(**kwargs)``.
      Only pass optional keys that are present, so the dataclass defaults
      apply to the rest.
    * Thresholds are not validated here: ``classify`` already does that,
      and two copies of one rule drift apart. (The run fails before any
      pixel is read, since ``classify`` raises when it is built.)
    """
    raise NotImplementedError("Phase 5: write load_config")
