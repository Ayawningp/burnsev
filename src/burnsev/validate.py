"""Phase 7: validating severity against independent reference data.

Phases 0-6 prove the map is internally consistent. This phase asks whether
it is *right*: does a source that never saw our pipeline agree with it?

Pipeline:

    reference file --load_reference--> points (any CRS) --+
                                                          +--sample_classes--> predicted class ids
    severity raster (Phase 4/5 classes) ------------------+
                                                                      |
    reference labels --apply_crosswalk--+                             |
    predicted ids ----apply_crosswalk---+--> agreement labels --> accuracy_report --> to_fact_confusion
                                                                      |                   |
    urban polygons --flag_within--> groups --> accuracy_by_group -----+            write_parquet

The crosswalk
-------------
DINS measures *structure damage*; dNBR measures *vegetation change*. They
are different quantities, so there is no "correct" mapping between them.
Both sides are mapped onto a small shared set of **agreement classes**
(e.g. none / damaged / destroyed), and the confusion matrix is built on
those. The mapping lives in a TOML file (``configs/crosswalk_dins.toml``),
not in code, and you write it down BEFORE you look at any results.

Accuracy
--------
Rows of the matrix are reference classes, columns are predicted classes,
n_ij = number of points with reference class i and predicted class j.

    overall = sum_k n_kk / N
    PA_k    = n_kk / sum_j n_kj     (producer's: of the reference k points, how many did we get?)
    UA_k    = n_kk / sum_i n_ik     (user's: of the points we called k, how many really are?)

What is done for you vs. what you write
---------------------------------------
* Done: constants, ``Crosswalk``, ``load_crosswalk``, ``AccuracyReport``,
  ``write_parquet``.
* YOU WRITE: ``load_reference``, ``sample_classes``, ``apply_crosswalk``,
  ``confusion``, ``accuracy_report``, ``flag_within``,
  ``accuracy_by_group``, ``to_fact_confusion``.
* Live run (scripts/validate_palisades.py) — YOU WRITE: ``open_classes``,
  ``select_incident``, ``validate_points``, ``fact_table``.

Everything here computes: a few thousand points is small. Do not load a
full raster to sample a handful of points, though: index the pixels you need.
"""
from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Mapping, NamedTuple, Sequence

import geopandas as gpd
import numpy as np  # noqa: F401  (you will need it)
import pandas as pd
import pyogrio
import rasterio
import xarray as xr

import odc.geo.xr  # noqa: F401  (registers the .odc accessor)
from odc.geo.geobox import GeoBox  # noqa: F401  (you will need it)
from odc.geo.xr import wrap_xr  # noqa: F401  (you will need it)

from burnsev.crs import CRSMismatchError, assert_crs, map_to_pixel  # noqa: F401
from burnsev.output import atomic_path
from burnsev.severity import CLASS_NAMES, NODATA_CLASS

# sample_classes codes for points that have no measurement.
OUTSIDE = -1  # point falls outside the raster
UNMEASURABLE = (NODATA_CLASS, OUTSIDE)  # NODATA_CLASS (255): pixel is NoData

# Columns of the Phase 7 fact table (a Power BI input in Phase 12).
FACT_CONFUSION_COLUMNS = (
    "fire_id",           # str
    "reference_source",  # str, e.g. "dins"
    "group",             # str, "all" or a land-cover group such as "urban"
    "reference_class",   # str, agreement label
    "predicted_class",   # str, agreement label
    "count",             # int64, number of points in this cell (0 included)
)


# --------------------------------------------------------------------------
# Crosswalk config (done for you)
# --------------------------------------------------------------------------

class Crosswalk(NamedTuple):
    """Maps both sides onto shared agreement classes.

    labels : tuple of str
        The agreement classes, in display order (also matrix row/column order).
    reference : dict str -> str
        Reference label (e.g. a DINS ``DAMAGE`` value) -> agreement class.
    predicted : dict int -> str
        burnsev severity class id (0..4) -> agreement class.
    skip : tuple of str
        Reference labels that carry no information (e.g. "Inaccessible").
        They are excluded and counted, never silently dropped.
    """

    labels: tuple[str, ...]
    reference: dict[str, str]
    predicted: dict[int, str]
    skip: tuple[str, ...] = ()


def load_crosswalk(path: str | Path, n_classes: int = len(CLASS_NAMES)) -> Crosswalk:
    """Read a crosswalk TOML file. See ``configs/crosswalk_dins.toml``.

    Raises ``ValueError`` if an entry maps to something not in ``labels``
    (including an empty string you have not filled in yet), if ``predicted``
    does not cover exactly the classes 0..n_classes-1, or if a label is both
    mapped and skipped.
    """
    path = Path(path)
    with path.open("rb") as f:
        raw = tomllib.load(f)

    unknown = set(raw) - {"labels", "reference", "predicted", "skip"}
    if unknown:
        raise ValueError(f"{path.name}: unknown keys {sorted(unknown)}")
    for key in ("labels", "reference", "predicted"):
        if key not in raw:
            raise ValueError(f"{path.name}: missing key {key!r}")

    labels = tuple(raw["labels"])
    if len(set(labels)) != len(labels) or not labels:
        raise ValueError(f"{path.name}: labels must be non-empty and unique, got {labels}")

    def _check(side: str, mapping: Mapping) -> None:
        for k, v in mapping.items():
            if v not in labels:
                raise ValueError(
                    f"{path.name}: [{side}] {k!r} maps to {v!r}, which is not one of "
                    f"labels {labels}. Fill it in before looking at any results."
                )

    reference = {str(k): v for k, v in raw["reference"].items()}
    predicted = {int(k): v for k, v in raw["predicted"].items()}
    _check("reference", reference)
    _check("predicted", predicted)
    if set(predicted) != set(range(n_classes)):
        raise ValueError(
            f"{path.name}: [predicted] must map exactly the classes 0..{n_classes - 1}, "
            f"got {sorted(predicted)}"
        )
    skip = tuple(raw.get("skip", ()))
    both = set(skip) & set(reference)
    if both:
        raise ValueError(f"{path.name}: {sorted(both)} are both mapped and skipped")
    return Crosswalk(labels, reference, predicted, skip)


# --------------------------------------------------------------------------
# YOU WRITE: 1. reading the reference
# --------------------------------------------------------------------------

def load_reference(path: str | Path, label_col: str) -> gpd.GeoDataFrame:
    """Read reference points (GeoJSON, GeoPackage, shapefile...) and check them.

    Rules
    -----
    * ``path`` does not exist -> ``FileNotFoundError`` naming it.
    * The file has no CRS -> ``CRSMismatchError``. Never assume EPSG:4326.
    * ``label_col`` missing -> ``ValueError`` naming it.
    * Every geometry must be a non-empty ``Point``. A missing/empty geometry,
      a MultiPoint or a Polygon -> ``ValueError``. (A polygon "sampled" at
      its centroid is a decision you would have to make on purpose.)
    * Return the GeoDataFrame in the file's own CRS. Reprojecting is
      ``sample_classes``'s job: it knows the target CRS.

    Hints
    -----
    * ``gpd.read_file``. A shapefile without its ``.prj`` sidecar is the
      classic way to end up with ``crs=None``.
    * ``gdf.geom_type``, ``gdf.geometry.is_empty`` and ``.isna()``.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist")

    gdf = gpd.read_file(path)
    if gdf.crs is None:
        raise CRSMismatchError(f"{path} has no CRS")

    if label_col not in gdf.columns:
        raise ValueError(f"{path} has no column {label_col!r}")

    if len(gdf) == 0:
        raise ValueError(f"{path} has no geometries")

    if gdf.geometry.is_empty.any():
        raise ValueError(f"{path} has empty geometries")

    if not all(gdf.geom_type == "Point"): 
        raise ValueError(f"{path} has non-Point geometries")

    return gdf
    


# --------------------------------------------------------------------------
# YOU WRITE: 2. point-in-raster sampling
# --------------------------------------------------------------------------

def sample_classes(points: gpd.GeoDataFrame, classes: xr.DataArray) -> pd.Series:
    """The severity class of the pixel each point falls in.

    ``classes`` is the uint8 class raster from Phase 4 (``classify``) or
    re-opened from Phase 5's ``severity.tif``; it carries its grid in
    ``classes.odc.geobox``.

    Rules
    -----
    * ``points.crs`` is None -> ``CRSMismatchError``. ``classes.odc.crs`` is
      None -> ``CRSMismatchError``. Guessing either is how you end up
      sampling the Pacific.
    * ``classes`` must be 2-D ``(y, x)`` with an integer dtype, else
      ``TypeError`` (a float dNBR passed by mistake would "work" and be wrong).
    * Every geometry must be a ``Point``, else ``ValueError``.
    * Reproject the POINTS to the raster's CRS (``to_crs``), never the raster
      to the points, then ``assert_crs`` before sampling. Do not modify the
      caller's GeoDataFrame.
    * Pixel convention: a point belongs to the pixel whose half-open box
      [left, right) x (bottom, top] contains it, i.e. floor of the inverse
      affine. A point exactly on a shared edge goes right / down. A point on
      the raster's outer right or bottom edge is outside.
    * Result: ``pd.Series`` of dtype ``int16``, same index as ``points``,
      named ``"predicted_class"``. Value = class id; ``NODATA_CLASS`` (255)
      where the pixel is NoData; ``OUTSIDE`` (-1) where the point is off
      the raster. Unmeasurable points stay in the result with their code.

    Hints
    -----
    * You already wrote ``map_to_pixel(transform, x, y)`` in Phase 0.
      ``classes.odc.geobox.affine`` is the transform.
    * ``points.geometry.x`` / ``.y`` give coordinate arrays.
    * Index only the pixels you need: ``classes.values[rows, cols]`` on the
      in-bounds subset is fine for a few thousand points. (For a huge lazy
      raster you would use ``classes.isel(y=xr.DataArray(rows),
      x=xr.DataArray(cols))``: vectorised "pointwise" indexing.)
    * The trap: ``set_crs`` relabels coordinates without moving them.
    """
    if points.crs is None:
        raise CRSMismatchError("points have no CRS")
    if classes.odc.crs is None:
        raise CRSMismatchError("classes raster has no CRS")

    if classes.dims != ("y", "x") or not np.issubdtype(classes.dtype, np.integer):
        raise TypeError("classes must be a 2-D ('y', 'x') integer array")
    if points.geom_type.nunique() != 1 or points.geom_type.iloc[0] != "Point":
        raise ValueError("all geometries must be Points")

    #Reproject points to the raster's CRS without mutating
    points_reproj = points.to_crs(classes.odc.crs)
    assert_crs(points_reproj, classes.odc.crs)

    #Default output series with OUTSIDE
    result = pd.Series(OUTSIDE, index=points.index, name="predicted_class", dtype="int16")
    if len(points_reproj) == 0:
        return result

    #Map coordinates to pixel indices
    transform = classes.odc.geobox.affine
    xs = points_reproj.geometry.x.to_numpy()
    ys = points_reproj.geometry.y.to_numpy()

    coords = [map_to_pixel(transform, float(x), float(y)) for x, y in zip(xs, ys)]
    rows = np.array([r for r, _ in coords], dtype=np.int64)
    cols = np.array([c for _, c in coords], dtype=np.int64)

    # Half-open pixel convention: [0, height) and [0, width)
    height, width = classes.shape
    in_bounds = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)

    if np.any(in_bounds):
        valid_rows = rows[in_bounds]
        valid_cols = cols[in_bounds]
        sampled = classes.values[valid_rows, valid_cols].astype(np.int16)

        # Preserve NODATA_CLASS (255) if raster defines a different nodata value
        nodata_val = classes.attrs.get("nodata", classes.odc.nodata)
        if nodata_val is not None:
            sampled = np.where(sampled == nodata_val, NODATA_CLASS, sampled)

        result[in_bounds] = sampled

    return pd.Series(result, index=points.index, name="predicted_class")
    


# --------------------------------------------------------------------------
# YOU WRITE: 3. crosswalk application
# --------------------------------------------------------------------------

def apply_crosswalk(
    values: pd.Series, mapping: Mapping, *, missing: Sequence = ()
) -> pd.Series:
    """Map raw labels (reference strings or predicted class ids) to agreement classes.

    Rules
    -----
    * Each value in ``mapping`` -> its agreement class (a str).
    * Each value in ``missing`` -> ``pd.NA``. Use this for ``UNMEASURABLE``
      on the predicted side and ``Crosswalk.skip`` on the reference side.
    * Any other value -> ``ValueError`` naming it. (A DINS category you
      forgot to map must not quietly become "missing".)
    * Result dtype ``"string"`` (pandas' nullable string), same index and
      name as ``values``. Input not modified.

    Hint: ``Series.map`` returns NaN for unmapped values, so check for
    unknown values first, not after.
    """
    missing_set = set(missing)

    #Check for null/NAN values in the input series unless they are explicitly allowed in missing
    if values.isna().any():
        has_na_allowed = any(pd.isna(k) for k in mapping) or any(
            pd.isna(m) for m in missing_set
        )
        if not has_na_allowed:
            raise ValueError("Unmapped value in Series: <NA>")

    #Validate every non missing value is in mapping or missing
    unknown_values = set(values.dropna().unique()) - set(mapping.keys()) - missing_set
    if unknown_values:
        raise ValueError(f"Unmapped value(s) in Series: {sorted(unknown_values)}")

    # Build lookup dictionary mapping 'missing' items to pd.NA
    lookup = {k: v for k, v in mapping.items()}
    for item in missing_set:
        lookup[item] = pd.NA

    mapped = [pd.NA if pd.isna(v) else lookup[v] for v in values]

    return pd.Series(
        mapped,
        index=values.index,
        name=values.name,
        dtype="string",
    )


# --------------------------------------------------------------------------
# YOU WRITE: 4. confusion matrix
# --------------------------------------------------------------------------

def confusion(
    reference: pd.Series, predicted: pd.Series, labels: Sequence[str]
) -> pd.DataFrame:
    """Count points per (reference class, predicted class).

    Rules
    -----
    * ``reference`` and ``predicted`` must have identical indexes (same
      points, same order), else ``ValueError``. Do not let pandas align
      them for you.
    * Strict: any missing value, or any value not in ``labels``, on either
      side -> ``ValueError``. Splitting out unmeasurable points is
      ``accuracy_report``'s job.
    * Result: square ``DataFrame``, index = columns = ``labels`` in the
      given order (every label present, zero rows/columns included),
      ``index.name == "reference"``, ``columns.name == "predicted"``,
      dtype int64.

    Hint: ``pd.crosstab`` drops labels that never occur. ``.reindex``
    puts them back (with what fill value?).
    """
    if not reference.index.equals(predicted.index):
        raise ValueError("reference and predicted must have identical indexes")

    # Check for missing values
    if reference.isna().any():
        raise ValueError("reference contains missing values")
    if predicted.isna().any():
        raise ValueError("predicted contains missing values")

    # Check for unknown labels
    unknown_ref = set(reference.unique()) - set(labels)
    unknown_pred = set(predicted.unique()) - set(labels)
    if unknown_ref:
        raise ValueError(f"reference contains unknown labels: {sorted(unknown_ref)}")
    if unknown_pred:
        raise ValueError(f"predicted contains unknown labels: {sorted(unknown_pred)}")

    # Compute confusion matrix using crosstab
    matrix = pd.crosstab(reference, predicted, rownames=["reference"], colnames=["predicted"], dropna=False)

    # Reindex to ensure all labels are present
    matrix = matrix.reindex(index=labels, columns=labels, fill_value=0)

    return matrix


# --------------------------------------------------------------------------
# YOU WRITE: 5. accuracy report
# --------------------------------------------------------------------------

class AccuracyReport(NamedTuple):
    """Output of ``accuracy_report``. Floats are plain Python floats.

    matrix : DataFrame from ``confusion`` on the measurable points.
    overall : float, trace / n_measurable.
    producers, users : dict label -> float. NaN (not 0, not an error) where
        the row (PA) or column (UA) sum is 0: "no evidence" is not "wrong".
    n_measurable : points in the matrix.
    n_unmeasurable : reference known, prediction missing (NoData/outside).
    n_excluded : reference missing (a ``skip`` label such as "Inaccessible").
        A point missing on both sides counts as excluded.
    """

    matrix: pd.DataFrame
    overall: float
    producers: dict[str, float]
    users: dict[str, float]
    n_measurable: int
    n_unmeasurable: int
    n_excluded: int


def accuracy_report(
    reference: pd.Series, predicted: pd.Series, labels: Sequence[str]
) -> AccuracyReport:
    """Overall, producer's and user's accuracy, with the missing points counted.

    Rules
    -----
    * Inputs are ``apply_crosswalk`` outputs: agreement labels or ``pd.NA``.
      Same index check as ``confusion``.
    * Split the points into excluded / unmeasurable / measurable (see
      ``AccuracyReport``); n_measurable + n_unmeasurable + n_excluded ==
      len(reference).
    * Zero measurable points -> ``ValueError`` (an accuracy of 0/0 is not a
      result).
    * Compute PA/UA without ``RuntimeWarning`` for zero sums.
    """
    if not reference.index.equals(predicted.index):
        raise ValueError("reference and predicted must have identical indexes")

    # Split points into measurable, unmeasurable, and excluded
    measurable_mask = reference.notna() & predicted.notna()
    unmeasurable_mask = reference.notna() & predicted.isna()
    excluded_mask = reference.isna()

    n_measurable = int(measurable_mask.sum())
    n_unmeasurable = int(unmeasurable_mask.sum())
    n_excluded = int(excluded_mask.sum())

    if n_measurable == 0:
        raise ValueError("No measurable points to compute accuracy")

    # Compute confusion matrix for measurable points
    measurable_reference = reference[measurable_mask]
    measurable_predicted = predicted[measurable_mask]
    matrix = confusion(measurable_reference, measurable_predicted, labels)

    # Overall accuracy
    overall = float(np.trace(matrix.values) / n_measurable)

    # Producer's accuracy (PA)
    row_sums = matrix.sum(axis=1)
    producers = {label: (float(matrix.at[label, label] / row_sums[label]) if row_sums[label] > 0 else float('nan')) for label in labels}

    # User's accuracy (UA)
    col_sums = matrix.sum(axis=0)
    users = {label: (float(matrix.at[label, label] / col_sums[label]) if col_sums[label] > 0 else float('nan')) for label in labels}

    return AccuracyReport(
        matrix=matrix,
        overall=overall,
        producers=producers,
        users=users,
        n_measurable=n_measurable,
        n_unmeasurable=n_unmeasurable,
        n_excluded=n_excluded
    )


# --------------------------------------------------------------------------
# YOU WRITE: 6. land-cover groups
# --------------------------------------------------------------------------

def flag_within(points: gpd.GeoDataFrame, polygons: gpd.GeoDataFrame) -> pd.Series:
    """True where a point lies inside (or on the edge of) any polygon.

    Used to split results into urban/WUI vs wildland with a simple urban mask.

    Rules
    -----
    * Both must have a CRS, and the same CRS: ``assert_crs`` before the join
      and let it raise. Reprojecting is the caller's decision.
    * Result: bool Series, same index as ``points`` (one value per point,
      in order), named ``"within"``.
    * A point inside two overlapping polygons is still ONE True, not two rows.

    Hints
    -----
    * ``gpd.sjoin(points, polygons, predicate="intersects", how="left")``
      gives one row per (point, matching polygon) pair. That last part is
      the trap.
    * Or: ``points.intersects(polygons.union_all())`` for a small mask.
      Which one scales better to 100k points and 10k polygons, and why?
    """
    if points.crs is None or polygons.crs is None:
        raise CRSMismatchError("Both points and polygons must have a CRS")
    assert_crs(points, polygons.crs)

    # Create a union of all polygons for efficient intersection testing
    polygon_union = polygons.union_all()

    # Check if each point intersects with the polygon union
    within_series = points.geometry.intersects(polygon_union)

    return pd.Series(within_series.to_numpy(dtype=bool), index=points.index, name="within")


def accuracy_by_group(
    reference: pd.Series,
    predicted: pd.Series,
    groups: pd.Series,
    labels: Sequence[str],
) -> dict[str, AccuracyReport]:
    """One ``AccuracyReport`` per group value (e.g. "urban", "wildland").

    Rules
    -----
    * ``groups`` has the same index as ``reference``; missing values in
      ``groups`` -> ``ValueError`` (every point belongs to a group).
    * Keys are the group values as str, sorted.
    * The groups' matrices sum to the matrix of all points together, and the
      groups' counts sum to the overall counts.
    * A group with zero measurable points is left out of the result rather
      than raising. (Its points still show up in the overall counts.)
    """
    if not reference.index.equals(predicted.index) or not reference.index.equals(groups.index):
        raise ValueError("reference, predicted, and groups must have identical indexes")

    if groups.isna().any():
        raise ValueError("groups contains missing values")

    result = {}
    for group_value in sorted(groups.unique()):
        group_mask = groups == group_value
        group_reference = reference[group_mask]
        group_predicted = predicted[group_mask]

        #Skip only when there are zero measurable (non-missing) pairs
        measurable_count = int((group_reference.notna() & group_predicted.notna()).sum())
        if measurable_count == 0:
            continue

        result[str(group_value)] = accuracy_report(group_reference, group_predicted, labels)

    return result


# --------------------------------------------------------------------------
# YOU WRITE: 7. export
# --------------------------------------------------------------------------

def to_fact_confusion(
    report: AccuracyReport, *, fire_id: str, reference_source: str, group: str = "all"
) -> pd.DataFrame:
    """The matrix as a tidy (long) table: one row per cell, zeros included.

    Rules
    -----
    * Columns exactly ``FACT_CONFUSION_COLUMNS``, in that order.
    * ``len(result) == len(labels) ** 2``; row order = matrix order
      (reference outer, predicted inner).
    * ``count`` is int64 and sums to ``report.n_measurable``.
    * Text columns are plain ``object`` (str) dtype, so every fire's table
      concatenates and writes with the same schema.

    Why long, not the square matrix? Power BI (Phase 12) aggregates rows.
    A long table lets one measure compute PA, UA or overall for any slice
    (fire, group, reference source) without a column per class.

    Hint: ``matrix.stack()`` then ``.reset_index()``.
    """
    matrix = report.matrix
    stacked = matrix.stack().reset_index()
    stacked.columns = ["reference_class", "predicted_class", "count"]

    # Add metadata columns
    stacked["fire_id"] = fire_id
    stacked["reference_source"] = reference_source
    stacked["group"] = group

    # Reorder columns to match FACT_CONFUSION_COLUMNS
    result = stacked[list(FACT_CONFUSION_COLUMNS)].copy()

    # Ensure correct dtypes
    result["count"] = result["count"].astype("int64")
    for col in ["fire_id", "reference_source", "group", "reference_class", "predicted_class"]:
        result[col] = result[col].astype("object")

    return result


def write_parquet(df: pd.DataFrame, path: str | Path) -> Path:
    """Write a table atomically as Parquet (no pandas index column). Done for you."""
    path = Path(path)
    with atomic_path(path) as tmp:
        df.to_parquet(tmp, index=False, engine="pyarrow")
    return path


# ==========================================================================
# Live run: from files on disk to the fact table
# (used by scripts/validate_palisades.py; tested offline in test_validate.py)
# ==========================================================================

INCIDENT_COL = "INCIDENTNAME"  # DINS column naming the fire each point belongs to


# --------------------------------------------------------------------------
# YOU WRITE: 8. re-open the Phase 5 severity raster
# --------------------------------------------------------------------------

def open_classes(path: str | Path) -> xr.DataArray:
    """Read ``severity.tif`` back into the DataArray ``sample_classes`` expects.

    Rules
    -----
    * ``path`` does not exist -> ``FileNotFoundError`` naming it.
    * No CRS in the file -> ``CRSMismatchError``.
    * Exactly one band, else ``ValueError``.
    * dtype must be ``uint8``, else ``TypeError`` (dnbr.tif opened by
      mistake is float32).
    * The file's nodata must be exactly ``NODATA_CLASS`` (255), else
      ``ValueError``: a file with nodata unset, or set to 0, would turn
      NoData pixels into a real class or class 0 into NoData.
    * Result: 2-D ``(y, x)`` uint8 DataArray on the file's grid
      (``.odc.geobox`` has the file's transform, shape and CRS), values
      unchanged (255 stays 255, no masking to NaN).

    Hints
    -----
    * ``with rasterio.open(path) as src``: ``src.count``, ``src.dtypes``,
      ``src.nodata``, ``src.crs``, ``src.transform``, ``src.read(1)``.
    * ``GeoBox(shape, transform, crs)`` then ``wrap_xr(array, geobox)``.
      ``src.crs.to_wkt()`` is the safest way to hand rasterio's CRS to odc.
    * Read inside the ``with`` block: the array must not depend on an open
      file handle afterwards.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist")

    with rasterio.open(path) as src:
        if src.count != 1:
            raise ValueError(f"{path} must have exactly one band, got {src.count}")
        if src.dtypes[0] != "uint8":
            raise TypeError(f"{path} must have dtype uint8, got {src.dtypes[0]}")
        if src.nodata != NODATA_CLASS:
            raise ValueError(f"{path} must have nodata value {NODATA_CLASS}, got {src.nodata}")
        if src.crs is None:
            raise CRSMismatchError(f"{path} has no CRS")

        data = src.read(1)
        geobox = GeoBox(shape=data.shape, affine=src.transform, crs=src.crs.to_wkt())

    da = wrap_xr(data, geobox)
    da.attrs["nodata"] = NODATA_CLASS
    return da


# --------------------------------------------------------------------------
# YOU WRITE: 9. pick out one fire's points
# --------------------------------------------------------------------------

def select_incident(
    points: gpd.GeoDataFrame,
    perimeter: gpd.GeoDataFrame,
    *,
    name: str,
    name_col: str = INCIDENT_COL,
) -> gpd.GeoDataFrame:
    """The points that belong to fire ``name`` AND lie inside its perimeter.

    The statewide DINS file holds many fires. Either filter alone is wrong:
    * name only: keeps points geocoded far outside the fire (address errors);
    * perimeter only: keeps points from an EARLIER fire that burned the same
      ground (Woolsey 2018 near Malibu), compared against a 2025 map.

    Rules
    -----
    * Both must have a CRS, else ``CRSMismatchError``.
    * Reproject the PERIMETER to the points' CRS (one polygon, cheaper than
      thousands of points), then ``assert_crs`` before the spatial test.
    * ``name_col`` missing -> ``ValueError`` naming it. Name match is exact.
    * Inside = within or on the boundary (same as ``flag_within``).
    * No point passes both filters -> ``ValueError`` (almost always a typo
      in ``name`` or the wrong file).
    * Result: the matching rows unchanged, in the points' CRS, original
      index kept. Caller's GeoDataFrame not modified.

    Hint: build two boolean masks and combine them. You can reuse
    ``flag_within`` for the spatial one.
    """
    #both must have a CRS
    if points.crs is None or perimeter.crs is None:
        raise CRSMismatchError("Both points and perimeter must have a CRS")

    #name_col must exist in points
    if name_col not in points.columns:
        raise ValueError(f"points GeoDataFrame has no column {name_col!r}")

    # Filter by name
    name_mask = points[name_col] == name

    # Reproject perimeter to points' CRS
    perimeter_reproj = perimeter.to_crs(points.crs)
    assert_crs(perimeter_reproj, points.crs)

    # Flag points within the perimeter
    within_mask = flag_within(points, perimeter_reproj)

    # Combine masks
    combined_mask = name_mask & within_mask

    if not combined_mask.any():
        raise ValueError(f"No points found for fire '{name}' within its perimeter")

    return points[combined_mask].copy()


# --------------------------------------------------------------------------
# YOU WRITE: 10. the whole chain for one fire
# --------------------------------------------------------------------------

def validate_points(
    points: gpd.GeoDataFrame,
    classes: xr.DataArray,
    crosswalk: Crosswalk,
    *,
    label_col: str,
    groups: pd.Series | None = None,
) -> dict[str, AccuracyReport]:
    """sample -> crosswalk both sides -> reports, overall and per group.

    Rules
    -----
    * Predicted side: ``sample_classes`` then ``apply_crosswalk`` with
      ``missing=UNMEASURABLE``. Reference side: ``points[label_col]`` with
      ``missing=crosswalk.skip``.
    * Key ``"all"`` is always present: the report over every point.
    * With ``groups`` (same index as ``points``), add one key per group from
      ``accuracy_by_group``. A group literally named ``"all"`` ->
      ``ValueError`` (it would overwrite the overall report).
    * Key order: ``"all"`` first, then the groups sorted.
    """
    # Sample predicted classes
    predicted_classes = sample_classes(points, classes)

    # Apply crosswalk to predicted classes
    predicted_agreement = apply_crosswalk(predicted_classes, crosswalk.predicted, missing=UNMEASURABLE)

    # Apply crosswalk to reference labels
    reference_labels = points[label_col]
    reference_agreement = apply_crosswalk(reference_labels, crosswalk.reference, missing=crosswalk.skip)

    # Compute overall accuracy report
    overall_report = accuracy_report(reference_agreement, predicted_agreement, crosswalk.labels)

    reports = {"all": overall_report}

    # If groups are provided, compute accuracy by group
    if groups is not None:
        if "all" in groups.unique():
            raise ValueError("Group name 'all' is reserved for the overall report")
        group_reports = accuracy_by_group(reference_agreement, predicted_agreement, groups.astype(str), crosswalk.labels)
        reports.update(group_reports)

    return reports


# --------------------------------------------------------------------------
# YOU WRITE: 11. reports -> one fact table
# --------------------------------------------------------------------------

def fact_table(
    reports: Mapping[str, AccuracyReport], *, fire_id: str, reference_source: str
) -> pd.DataFrame:
    """Concatenate ``to_fact_confusion`` for every report, group = its key.

    Rules: columns ``FACT_CONFUSION_COLUMNS``; a fresh 0..n-1 index (no
    duplicated index from the parts); empty ``reports`` -> ``ValueError``.

    Power BI note: the "all" rows and the group rows are the SAME points
    counted twice. A measure summing ``count`` must filter ``group`` to one
    value ("all", or a set of non-overlapping groups) or it double-counts.
    """
    if not reports:
        raise ValueError("No reports provided")

    fact_tables = []
    for group, report in reports.items():
        fact_df = to_fact_confusion(report, fire_id=fire_id, reference_source=reference_source, group=group)
        fact_tables.append(fact_df)

    combined_fact_table = pd.concat(fact_tables, ignore_index=True)

    return combined_fact_table



# --------------------------------------------------------------------------
# YOU WRITE: 12. cut a statewide polygon layer down to one fire
# --------------------------------------------------------------------------

def clip_to_perimeter(
    path: str | Path,
    perimeter: gpd.GeoDataFrame,
    *,
    columns: Sequence[str],
    rename: Mapping[str, str] | None = None,
) -> gpd.GeoDataFrame:
    """The polygons of a large file that touch the perimeter, kept whole.

    Used once per fire to turn the 1.5 GB SILVIS WUI shapefile into a small
    GeoPackage (scripts/clip_wui.py). Works for any polygon layer GDAL reads.

    Rules
    -----
    * ``path`` does not exist -> ``FileNotFoundError`` naming it.
    * The file has no CRS, or ``perimeter`` has none -> ``CRSMismatchError``.
    * Read only what you need: pass ``bbox=`` (the perimeter's bounds IN THE
      FILE'S CRS) and ``columns=`` to ``gpd.read_file``. Never load the
      whole file. (The tests check the bbox you pass.)
    * A name in ``columns`` that the file doesn't have -> ``ValueError``
      naming it. GDAL silently drops unknown columns, so check first.
    * The bbox read returns 0 rows -> ``ValueError``. Almost always a bbox in
      the wrong CRS or the wrong file; GDAL won't tell you.
    * Keep a polygon if it INTERSECTS the perimeter, with its full original
      geometry. Do not cut it (no ``gpd.clip``, no ``.intersection``).
      Polygons in the bbox but not touching the perimeter are dropped.
    * None left after that -> ``ValueError``.
    * ``rename``: applied last; a key not in ``columns`` -> ``ValueError``.
    * Result: the requested columns (renamed) + geometry, in the FILE'S CRS,
      index 0..n-1. The caller's ``perimeter`` is not modified.

    Hints
    -----
    * The file's CRS and field names without reading any features:
      ``pyogrio.read_info(path)`` -> ``info["crs"]``, ``info["fields"]``.
      (Or ``gpd.read_file(path, rows=0)``.)
    * Reproject the perimeter POLYGON, then take ``.total_bounds``. Not two
      corner points: lines of latitude curve in a conic projection.
    * ``assert_crs(polygons, perimeter_in_file_crs.crs)`` before the
      intersects test.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist")

    #check crs match
    info = pyogrio.read_info(path)
    if info["crs"] is None:
        raise CRSMismatchError("File has no CRS")
    if perimeter.crs is None:
        raise CRSMismatchError("Perimeter has no CRS")

    #check columns exist in the file and match requested columns
    file_columns = set(info["fields"])
    for col in columns:
        if col not in file_columns:
            raise ValueError(f"Column '{col}' not found in file")

    #reproject perimeter to file's CRS and get its bounds
    perimeter_in_file_crs = perimeter.to_crs(info["crs"])
    bounds = tuple(perimeter_in_file_crs.total_bounds)

    #read only the necessary rows and columns from the file
    polygons = gpd.read_file(path, bbox=bounds, columns=columns + ["geometry"])

    if len(polygons) == 0:
        raise ValueError("No rows returned for the given bounding box")

    #keep only polygons that intersect the perimeter
    polygons = polygons[polygons.intersects(perimeter_in_file_crs.union_all())]

    if len(polygons) == 0:
        raise ValueError("No polygons intersect the perimeter")

    assert_crs(polygons, perimeter_in_file_crs.crs)

    #apply renaming if specified
    if rename:
        for old_name, new_name in rename.items():
            if old_name not in polygons.columns:
                raise ValueError(f"Column '{old_name}' not found for renaming")
        polygons = polygons.rename(columns=rename)

    return polygons
