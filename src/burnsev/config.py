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
    # display_name = "Palisades"         # Phase 9: for reports; name stays the key
    # biome = "chaparral"

What is done for you vs. what you write
---------------------------------------
* Done: ``FireConfig``, ``FIRES``, ``REQUIRED_KEYS``, ``OPTIONAL_KEYS``.
* YOU WRITE: ``load_config``.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from burnsev.clean import KEEP
from burnsev.load import RESOLUTION, TARGET_CRS
from burnsev.severity import EFFIS_THRESHOLDS

import tomllib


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
    name : str
        A stable id (output folder, ``fire_id`` in every table): never rename it.
    display_name, biome : str
        Phase 9: labels for ``dim_fire``. Free to change.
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
    display_name: str = ""  # "" = use name
    biome: str = "unspecified"


# Paths here are relative to the current directory: run from the repo root.
FIRES: dict[str, FireConfig] = {
    "palisades": FireConfig(
        name="palisades",
        perimeter=Path("data/palisades_perimeter.geojson"),
        fire_start=date(2025, 1, 7),
        fire_end=date(2025, 1, 31),
        pre_window=(date(2024, 12, 1), date(2025, 1, 6)),
        post_window=(date(2025, 2, 1), date(2025, 2, 28)),  # initial assessment
        display_name="Palisades",
        biome="chaparral / urban",
    ),
}

REQUIRED_KEYS = ("name", "perimeter", "fire_start", "fire_end", "pre_window", "post_window")
OPTIONAL_KEYS = ("items", "out_dir", "max_cloud", "thresholds", "keep", "crs", "resolution",
                 "display_name", "biome")


# --------------------------------------------------------------------------
# YOU WRITE: TOML file -> FireConfig
# --------------------------------------------------------------------------

def _is_strict_date(val: object) -> bool:
    """Return True if val is a datetime.date, but NOT a datetime.datetime."""
    return isinstance(val, date) and not isinstance(val, datetime)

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
    #Load toml
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Path Does not exist {config_path}")
    with config_path.open("rb") as f:
        raw = tomllib.load(f)

    #Check for unknown keys
    allowed_keys = set(REQUIRED_KEYS) | set(OPTIONAL_KEYS)
    for key in raw:
        if key not in allowed_keys:
            raise ValueError(f"Unknown configuration key: '{key}'")

    #Check for missing keys
    for key in REQUIRED_KEYS:
        if key not in raw:
            raise ValueError(f"Missing configuration key: '{key}'")

    #Validate Date types
    for key in ("fire_start", "fire_end"):
        if not _is_strict_date(raw[key]):
            raise ValueError(f"'{key}' must be a TOML date, got {type(raw[key]).__name__}")

    for key in ("pre_window", "post_window"):
        win = raw[key]
        if not isinstance(win, list) or len(win) != 2:
            raise ValueError(f"'{key}' must be a list of exactly 2 dates")
        if not all(_is_strict_date(d) for d in win):
            raise ValueError(f"All elements in '{key}' must be TOML dates")
        
    #Validate chronlogical ordering
    fire_start = raw["fire_start"]
    fire_end = raw["fire_end"]
    if (fire_start >= fire_end):
        raise ValueError("fire_start must be <= fire_end")

    if "pre_window" in raw:
        pre_start, pre_end = raw["pre_window"]
        if not (pre_start <= pre_end):
            raise ValueError("pre_window start must be <= end")
        if not (pre_end < fire_start):
            raise ValueError("pre_window must end before fire_start")

    if "post_window" in raw:
        post_start, post_end = raw["post_window"]
        if not (post_start <= post_end):
            raise ValueError("post_window start must be <= end")
        if not (post_start > fire_end):
            raise ValueError("post_window must start after fire_end")

    #build kwargs for FireConfig
    kwargs: dict[str, object] = {}
    base_dir = config_path.parent

    for key, val in raw.items():
        #resolve relative paths against TOML file's directory
        if key in ("perimeter", "items", "out_dir"):
            p = Path(val)
            kwargs[key] = p if p.is_absolute() else base_dir / p
        #type conversion
        elif key in ("pre_window", "post_window"):
            kwargs[key] = tuple(val)
        elif key == "thresholds":
            kwargs[key] = tuple(float(x) for x in val)
        elif key == "keep":
            kwargs[key] = tuple(int(x) for x in val)
        elif key in ("resolution", "max_cloud"):
            kwargs[key] = float(val)
        else:
            kwargs[key] = val

    return FireConfig(**kwargs)