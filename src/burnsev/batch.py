"""Phase 9: run the pipeline for several fires; one failure doesn't stop the rest.

    config files --load_config--> FireConfigs --pipeline.run, one by one-->
        BatchReport(runs=[...], failures=[...])

Library code, like ``pipeline.py``: it logs and returns, never prints or
exits. The CLI turns ``failures`` into an exit code.

The issue says ``run_batch -> list[Result]``. A list of the fires that worked
can't tell the caller that one is missing, so this returns a report with both.

What is done for you vs. what you write
---------------------------------------
* Done: ``FireRun``, ``FireFailure``, ``BatchReport``, ``logger``.
* YOU WRITE: ``utm_mismatch``, ``run_batch``.
"""
from __future__ import annotations

import logging
import time  # noqa: F401  (you will need it)
from datetime import datetime
from pathlib import Path
from typing import NamedTuple, Sequence

from pyproj import CRS

from burnsev import pipeline  # call pipeline.run(...): the tests patch it
from burnsev.config import FireConfig, load_config  # noqa: F401
from burnsev.crs import utm_epsg  # noqa: F401  (you will need it)

logger = logging.getLogger(__name__)


class FireRun(NamedTuple):
    """One fire that worked."""

    config: FireConfig
    result: pipeline.Result
    seconds: float


class FireFailure(NamedTuple):
    """One config that didn't. ``error`` is ``"ValueError: the message"``."""

    config_path: Path
    error: str


class BatchReport(NamedTuple):
    """Both lists are in the order the configs were given."""

    runs: list[FireRun]
    failures: list[FireFailure]


# --------------------------------------------------------------------------
# YOU WRITE: 1. is this config in the right UTM zone?
# --------------------------------------------------------------------------

def utm_mismatch(config: FireConfig) -> int | None:
    """The EPSG code the fire's UTM zone suggests, or None if ``config.crs`` agrees.

    Intuition: UTM cuts the world into 6-degree strips, each with its own flat
    map that is accurate only near the strip's middle. California has two
    strips, 10N and 11N, split at 120 W. ``FireConfig.crs`` defaults to 11N
    because Phase 1 was about Palisades, so a northern California config that
    leaves ``crs`` out silently gets the wrong strip. Nothing crashes. But the
    scenes are stored in zone 10, so every pixel is resampled onto a tilted
    grid, and areas come out a few tenths of a percent off.

    Rules
    -----
    * Use the centre of the perimeter's lon/lat bounds, then ``utm_epsg``.
    * ``config.crs`` is that zone -> ``None``. Anything else -> the suggested
      code as an int.
    * Bad perimeter files raise whatever ``pipeline.read_perimeter`` raises.

    Hint: ``read_perimeter`` already returns the perimeter in EPSG:4326.
    ``config.crs`` is text; compare CRS objects or EPSG codes, not strings.
    """
    aoi_4326, _ = pipeline.read_perimeter(config.perimeter, config.crs)

    minx, miny, maxx, maxy = aoi_4326.total_bounds
    lon_center = float(minx + maxx) / 2
    lat_center = float(miny + maxy) / 2
    suggested_epsg = utm_epsg(lon_center, lat_center)
    
    if CRS.from_user_input(config.crs).to_epsg() == suggested_epsg:
        return None
    
    return suggested_epsg
    


# --------------------------------------------------------------------------
# YOU WRITE: 2. the batch
# --------------------------------------------------------------------------

def run_batch(
    config_paths: Sequence[str | Path], *, now: datetime | None = None
) -> BatchReport:
    """Run every config; collect what worked and what didn't.

    Steps
    -----
    1. ``load_config`` each path. One that doesn't load is a ``FireFailure``,
       not the end of the batch.
    2. Two loaded configs with the same ``name`` -> ``ValueError`` naming it,
       BEFORE any fire runs. They'd write to the same folder and share a
       ``fire_id``, and the second would silently replace the first.
    3. For each config: log a WARNING naming the fire and the suggested code
       if ``utm_mismatch`` returns one (then run it anyway), then
       ``pipeline.run(config, now=now)``, timed with ``time.perf_counter``.
    4. Log each fire's name and seconds at INFO.

    Rules
    -----
    * Empty ``config_paths`` -> ``ValueError``.
    * A failing fire is logged at ERROR with its traceback, and the next fire
      still runs. Ctrl+C stops the batch.
    * ``runs`` and ``failures`` each keep the input order. A config that fails
      to load comes before or after one that fails to run according to its
      place in ``config_paths``.

    Think about: the CLI catches only ``USER_ERRORS`` so that bugs stay
    visible. Here you want ``except Exception``: a network error on fire 2
    must not cost you fires 3 and 4. What keeps a real bug visible now?

    Hints
    -----
    * ``logger.exception(...)`` inside ``except`` logs at ERROR and appends the
      traceback.
    * Which exceptions does ``except Exception`` NOT catch? You used the same
      fact, the other way round, in ``atomic_path``.
    """
    if not config_paths:
        raise ValueError("No config paths provided")

    def describe(exc: BaseException) -> str:
        return f"{type(exc).__name__}: {exc}"

    # Phase 1: load everything, so duplicate names are caught before any run.
    # Each entry is (path, config) or (path, FireFailure), in input order.
    loaded: list[tuple[Path, FireConfig | FireFailure]] = []
    seen_names: set[str] = set()
    for raw in config_paths:
        path = Path(raw)
        try:
            config = load_config(path)
        except Exception as exc:
            logger.exception("Config %s failed to load", path)
            loaded.append((path, FireFailure(path, describe(exc))))
            continue
        if config.name in seen_names:
            raise ValueError(f"Duplicate fire name {config.name!r} (in {path})")
        seen_names.add(config.name)
        loaded.append((path, config))

    # Phase 2: run each fire; except Exception lets KeyboardInterrupt through.
    runs: list[FireRun] = []
    failures: list[FireFailure] = []
    for path, item in loaded:
        if isinstance(item, FireFailure):
            failures.append(item)
            continue
        config = item
        try:
            mismatch = utm_mismatch(config)
            if mismatch is not None:
                logger.warning(
                    "Fire %s: crs is %s but its UTM zone suggests EPSG:%d",
                    config.name, config.crs, mismatch,
                )
            start = time.perf_counter()
            result = pipeline.run(config, now=now)
            elapsed = time.perf_counter() - start
        except Exception as exc:
            logger.exception("Fire %s failed", config.name)
            failures.append(FireFailure(path, describe(exc)))
            continue
        logger.info("Fire %s finished in %.2f s", config.name, elapsed)
        runs.append(FireRun(config, result, elapsed))

    return BatchReport(runs=runs, failures=failures)
