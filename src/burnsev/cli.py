"""Phase 5: the ``burnsev`` command.

    burnsev --fire palisades
    burnsev --config myfire.toml -v
    burnsev --fire palisades --items saved.json --out /tmp/run1

The CLI is a thin shell around the library: parse arguments, build a
``FireConfig``, call ``pipeline.run``, report. No pipeline logic here, so
everything worth testing is testable without a terminal.

Exit codes (the tests check them)
---------------------------------
0   success; the output paths are printed to stdout, one per line.
2   a user error: bad or missing arguments, unknown fire, config or
    perimeter file missing or invalid, no usable scenes. One line on stderr
    in argparse's format, ``burnsev: error: <message>``, and no traceback.
other  a bug. Do NOT catch it: let the traceback show (Python exits 1).

What is done for you vs. what you write
---------------------------------------
* Done: ``PROG``, ``USER_ERRORS``, ``src/burnsev/__main__.py``
  (so ``python -m burnsev`` works too).
* YOU WRITE: ``build_parser``, ``config_from_args``, ``main``.
* YOU ADD: the console-script entry point in ``pyproject.toml``.

Phase 9 adds a second command
-----------------------------
    burnsev batch configs/palisades.toml configs/fires/*.toml --out outputs/tables

Its exit codes: 0 all fires worked, 2 user error (as above), 3 at least one
fire failed (the tables hold the others). 3 and not 1, because 1 already means
"a bug, see the traceback".

* Done: ``build_batch_parser``, ``expand_patterns``, the dispatch in ``main``.
* YOU WRITE: ``batch_main``.

Phase 10 adds zones to it (wiring done for you)
-----------------------------------------------
    burnsev batch ... --zones data/cb_2024_06_tract_500k.zip

The fact table then also has rows per census tract, and the tracts' outlines go
to ``--out/zones_census_tract.geojson``. The zone file is read BEFORE the fires
run, so a wrong column name fails in seconds and not after the last fire.
"""
from __future__ import annotations

import argparse
import dataclasses
import glob
import logging
import pathlib
import sys
from typing import Sequence

from burnsev import pipeline  # call pipeline.run(...): a test patches it
from burnsev.batch import run_batch  # noqa: F401  (you will need it)
from burnsev.config import FIRES, FireConfig, load_config  # noqa: F401
from burnsev.export import (  # noqa: F401  (you will need it)
    TABLES_PROVENANCE,
    build_tables,
    build_tables_provenance,
    used_zones,
    write_tables,
)
from burnsev.output import file_sha256, package_version, write_json  # noqa: F401
from burnsev.stac import NoSceneError
from burnsev.zones import export_display_geometry, load_zones

PROG = "burnsev"

# The exceptions that mean "the user gave bad input" (CRSMismatchError is a
# ValueError). Everything else is a bug and must propagate.
USER_ERRORS = (ValueError, FileNotFoundError, NoSceneError)

EXIT_SOME_FAILED = 3  # Phase 9: the batch finished, but not every fire did


# --------------------------------------------------------------------------
# YOU WRITE: 1. the arguments
# --------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    """The argument parser. Options:

    * ``--fire NAME`` or ``--config PATH``: exactly one is required
      (a mutually exclusive, required group).
    * ``--perimeter PATH``, ``--items PATH``, ``--out DIR``: optional
      overrides of the config's ``perimeter``, ``items``, ``out_dir``.
    * ``-v`` / ``--verbose``: log at INFO instead of WARNING.
    * ``--version``: prints ``burnsev <version>`` and exits 0.

    Hints
    -----
    * ``argparse.ArgumentParser(prog=PROG, description=...)``.
    * ``parser.add_mutually_exclusive_group(required=True)``.
    * ``type=pathlib.Path`` turns strings into Paths for you.
    * ``action="version", version=f"{PROG} {package_version()}"``.
    * Should ``--fire`` use ``choices=sorted(FIRES)``? Try it and read the
      error message argparse produces for ``--fire nosuch``.
    """
    parser = argparse.ArgumentParser(
        prog=PROG, 
        description="Burn severity analysis",
        epilog="Several fires at once: burnsev batch --help",
    )

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--fire", 
        choices=sorted(FIRES), 
        help="The fire to analyze"
     )
    group.add_argument(
        "--config", 
        type=pathlib.Path, 
        help="Path to the config file"
    )
    parser.add_argument(
        "--perimeter", 
        type=pathlib.Path, help="Override the perimeter file path"
    )
    parser.add_argument(
        "--items", 
        type=pathlib.Path, 
      help="Override the items file"
    )
    parser.add_argument(
        "--out", 
        type=pathlib.Path, 
        help="Override the output directory"
    )
    parser.add_argument(
        "-v", 
        "--verbose", 
        action="store_true", 
        help="Log at INFO level instead of WARNING"
    )
    parser.add_argument(
        "--version", 
        action="version", 
        version=f"{PROG} {package_version()}", 
        help="Show program's version number and exit"
    )

    return parser

# --------------------------------------------------------------------------
# YOU WRITE: 2. arguments -> FireConfig
# --------------------------------------------------------------------------

def config_from_args(args: argparse.Namespace) -> FireConfig:
    """Pick the base config and apply the overrides.

    Rules
    -----
    * ``--fire``: ``FIRES[name]``. Unknown name -> ``ValueError`` listing
      the known fires (if your parser already enforces ``choices``, this
      branch can't be reached from the CLI; keep it for library callers).
    * ``--config``: ``load_config(path)`` (its errors propagate).
    * Each override that was given replaces that one field; the rest of the
      config is unchanged. ``FireConfig`` is frozen: use
      ``dataclasses.replace``.
    """
    if args.fire:
        if args.fire not in FIRES:
            raise ValueError(
                f"Unknown fire '{args.fire}'. Known fires: {', '.join(sorted(FIRES))}"
            )
        config = FIRES[args.fire]
    else:
        config = load_config(args.config)

    overrides = {}
    if args.perimeter is not None:
        overrides["perimeter"] = args.perimeter
    if args.items is not None:
        overrides["items"] = args.items
    if args.out is not None:
        overrides["out_dir"] = args.out
    if overrides:
        return dataclasses.replace(config, **overrides)
    return config



# --------------------------------------------------------------------------
# YOU WRITE: 3. the command
# --------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    """Entry point. ``argv=None`` means ``sys.argv[1:]`` (argparse does that).

    Steps
    -----
    1. ``parser = build_parser()``; ``args = parser.parse_args(argv)``.
    2. Logging: ``logging.basicConfig(level=..., format=...)``, INFO with
       ``-v`` else WARNING. Logs go to stderr; stdout is for results only,
       so ``burnsev ... > paths.txt`` captures just the paths.
    3. Build the config and call ``pipeline.run(config)``, catching ONLY
       ``USER_ERRORS``; for those call ``parser.error(str(err))``, which
       prints ``burnsev: error: ...`` and exits 2 for you.
    4. Print the four output paths to stdout and return 0.

    Hints
    -----
    * Why not ``except Exception``? A ``KeyError`` from a typo in your code
      would then look like "bad input" with no traceback: the bug hides.
      Industry rule: catch narrowly, at the boundary, and nowhere else.
    * The console-script wrapper does ``sys.exit(main())``, so returning
      an int is enough; don't call ``sys.exit`` yourself.
    * In ``pyproject.toml``::

          [project.scripts]
          burnsev = "burnsev.cli:main"

      then reinstall (``python -m pip install -e ".[dev]"``) so the
      ``burnsev`` command exists.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["batch"]:  # Phase 9
        return batch_main(argv[1:])

    parser = build_parser()
    args = parser.parse_args(argv)

    logger = logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
        stream=sys.stderr,
        force=True,
    )
    try:
        config = config_from_args(args)
        paths = pipeline.run(config)
    except USER_ERRORS as err:
        parser.error(str(err))

    for path in (
        paths.dnbr_path,
        paths.severity_path,
        paths.areas_path,
        paths.provenance_path,
    ):
        print(path)
    return 0


# --------------------------------------------------------------------------
# Phase 9: burnsev batch
# --------------------------------------------------------------------------

def build_batch_parser() -> argparse.ArgumentParser:
    """Arguments of ``burnsev batch``. Done for you."""
    parser = argparse.ArgumentParser(
        prog=f"{PROG} batch", description="Run several fires and export the star schema tables"
    )
    parser.add_argument("configs", nargs="+", metavar="CONFIG", help="TOML files or glob patterns")
    parser.add_argument(
        "--out", type=pathlib.Path, default=pathlib.Path("outputs/tables"),
        help="Folder for the Parquet tables (default: %(default)s)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Log at INFO level")
    zones = parser.add_argument_group("zones (Phase 10)", "defaults fit Census Bureau tract files")
    zones.add_argument("--zones", type=pathlib.Path, help="Polygon file: also export areas per zone")
    zones.add_argument("--zone-id", default="GEOID", help="Its id column (default: %(default)s)")
    zones.add_argument("--zone-name", default="NAMELSAD", help="Its name column (default: %(default)s)")
    zones.add_argument("--zone-type", default="census_tract",
                       help="Label in dim_zone and in the GeoJSON's name (default: %(default)s)")
    zones.add_argument("--zone-tolerance", type=float, default=20.0, metavar="METRES",
                       help="Simplification of the display outlines (default: %(default)s)")
    return parser


def expand_patterns(patterns: Sequence[str]) -> list[pathlib.Path]:
    """Expand globs ourselves: bash does it for you, PowerShell doesn't. Done for you.

    A plain path is kept even if the file is missing (``load_config`` reports
    that). A pattern that matches nothing -> ``ValueError``.
    """
    paths: list[pathlib.Path] = []
    for pattern in patterns:
        if not glob.has_magic(pattern):
            paths.append(pathlib.Path(pattern))
            continue
        matches = sorted(glob.glob(pattern))
        if not matches:
            raise ValueError(f"no config file matches {pattern!r}")
        paths.extend(pathlib.Path(m) for m in matches)
    return paths


# --------------------------------------------------------------------------
# YOU WRITE: 4. the batch command
# --------------------------------------------------------------------------

def batch_main(argv: Sequence[str]) -> int:
    """``burnsev batch``. ``argv`` is what follows the word "batch".

    Steps
    -----
    1. Parse, set up logging as in ``main``, ``expand_patterns``.
    2. ``run_batch``. ``USER_ERRORS`` from here or step 1 (no match, duplicate
       names) -> ``parser.error``, exit 2.
    3. If any fire worked: ``build_tables``, ``write_tables`` into ``--out``,
       then ``build_tables_provenance`` with ``write_json`` to
       ``--out/TABLES_PROVENANCE``. Print each path written to stdout.
    4. One line per failure on stderr: the config file name and the error.
    5. Return 0 if nothing failed, else ``EXIT_SOME_FAILED``.

    Rules
    -----
    * Every fire failed -> nothing written, existing tables untouched.
    * An export error is a bug in our code, not bad input: don't catch it.
      Keep the ``try`` around steps 1-2 only.
    """
    main_parser = build_batch_parser()
    try:
        args = main_parser.parse_args(argv)
        logging.basicConfig(
            level=logging.INFO if args.verbose else logging.WARNING,
            format="%(levelname)s: %(message)s",
        )
        config_paths = expand_patterns(args.configs)
        zones = None
        if args.zones is not None:  # Phase 10
            zones = load_zones(args.zones, args.zone_id, name_col=args.zone_name,
                               zone_type=args.zone_type)
        report = run_batch(config_paths)
    except USER_ERRORS as e:
        main_parser.error(str(e))  # exits 2

    # Outside the try: an export error is our bug, let it raise
    if report.runs:
        out = pathlib.Path(args.out)
        tables = build_tables(report.runs, zones)
        paths = write_tables(tables, out)
        prov = build_tables_provenance(report, tables)
        if zones is not None:  # Phase 10
            prov["zones"] = {"file": args.zones.name, "sha256": file_sha256(args.zones),
                             "id_column": args.zone_id, "zone_type": args.zone_type}
            used = used_zones(zones, tables["fact_class_area"])
            if not used.empty:
                paths["zones"] = export_display_geometry(
                    used, out / f"zones_{args.zone_type}.geojson", tolerance_m=args.zone_tolerance)
        paths["provenance"] = write_json(prov, out / TABLES_PROVENANCE)
        for path in paths.values():
            print(path)

    for failure in report.failures:
        print(f"{failure.config_path.name}: {failure.error}", file=sys.stderr)

    return 0 if not report.failures else EXIT_SOME_FAILED
