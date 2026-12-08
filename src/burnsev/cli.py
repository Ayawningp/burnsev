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
"""
from __future__ import annotations

import argparse
from typing import Sequence

from burnsev import pipeline  # call pipeline.run(...): a test patches it
from burnsev.config import FIRES, FireConfig, load_config  # noqa: F401
from burnsev.output import package_version  # noqa: F401
from burnsev.stac import NoSceneError

PROG = "burnsev"

# The exceptions that mean "the user gave bad input" (CRSMismatchError is a
# ValueError). Everything else is a bug and must propagate.
USER_ERRORS = (ValueError, FileNotFoundError, NoSceneError)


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
    raise NotImplementedError("Phase 5: write build_parser")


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
    raise NotImplementedError("Phase 5: write config_from_args")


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
    raise NotImplementedError("Phase 5: write main")
