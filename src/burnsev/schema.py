"""Phase 9: the table contract. The ONE place columns, types and keys are defined.

Star schema: facts hold numbers you add up, dimensions hold things you filter
or group by, and they join on keys.

    dim_fire --------(fire_id)----+
    dim_zone --------(zone_id)----+--< fact_class_area
    dim_severity_class (class_key)+

Three decisions that differ from the issue text, and why
--------------------------------------------------------
* ``class_key`` ("dnbr_effis:3"). ``class_id`` alone is not unique: since
  Phase 8, class 3 is "moderate_high" for EFFIS and "high" for Parks. The real
  key is (index, class_id), but a Power BI relationship joins ONE column, so
  the pair is packed into one.
* Unmeasured area has its own row (class_id 255), with ``hectares = 0`` and the
  area in ``masked_hectares``. It belongs to no severity class, and repeating
  it on every class row would make SUM(masked_hectares) five times too big.
* ``resolution_m`` is in the fact table, so 10 m and 20 m runs can't be mixed
  without it showing.

Phase 11 adds ``fact_recovery``: one row per fire, zone, class and month. Its
numbers are medians and fractions, which can't be added up or averaged again.
``BATCH_TABLES`` are the ones ``burnsev batch`` writes.

Grain of ``fact_class_area``: one row per fire, zone and class. Phase 9 has one
zone, the whole perimeter. Phase 10 adds census tracts, so the same hectares
appear once per zone TYPE: always filter on ``dim_zone.zone_type`` before
summing.

What is done for you vs. what you write
---------------------------------------
* Done: ``TableSpec``, ``TABLES``, ``BATCH_TABLES``.
* YOU WRITE: ``conform``, ``check_foreign_keys``.
"""
from __future__ import annotations

from typing import Mapping, NamedTuple

import pandas as pd
import pyarrow as pa


class TableSpec(NamedTuple):
    """One table's contract.

    schema : pyarrow schema: column names, order, types and nullability.
    key : columns that together identify a row (the grain).
    foreign_keys : column -> (dim table, column in it).
    """

    schema: pa.Schema
    key: tuple[str, ...]
    foreign_keys: Mapping[str, tuple[str, str]] = {}


def _col(name: str, type_: pa.DataType, nullable: bool = False) -> pa.Field:
    return pa.field(name, type_, nullable=nullable)


TABLES: dict[str, TableSpec] = {
    "dim_fire": TableSpec(
        pa.schema([
            _col("fire_id", pa.string()),        # stable slug = FireConfig.name
            _col("name", pa.string()),           # what people read; may change
            _col("start_date", pa.date32()),
            _col("post_scene_id", pa.string()),  # several tiles: joined with ","
            _col("area_ha", pa.float64()),       # rasterized perimeter
            _col("biome", pa.string()),
        ]),
        key=("fire_id",),
    ),
    "dim_severity_class": TableSpec(
        pa.schema([
            _col("class_key", pa.string()),      # "<index>:<class_id>"
            _col("class_id", pa.int64()),        # 255 = not measured
            _col("index", pa.string()),          # a key of sensitivity.INDEX_SPECS
            _col("name", pa.string()),
            _col("lower", pa.float64(), nullable=True),  # null = no lower bound
            _col("upper", pa.float64(), nullable=True),  # null = no upper bound
            _col("sort_order", pa.int64()),
        ]),
        key=("class_key",),
    ),
    "dim_zone": TableSpec(
        pa.schema([
            _col("zone_id", pa.string()),
            _col("zone_type", pa.string()),
            _col("name", pa.string()),
            # Phase 10: the WHOLE zone, burned or not. Null for "perimeter",
            # which is one zone shared by all fires (use dim_fire.area_ha).
            _col("area_ha", pa.float64(), nullable=True),
        ]),
        key=("zone_id",),
    ),
    "fact_class_area": TableSpec(
        pa.schema([
            _col("fire_id", pa.string()),
            _col("zone_id", pa.string()),
            _col("class_key", pa.string()),
            _col("class_id", pa.int64()),
            _col("index", pa.string()),
            _col("hectares", pa.float64()),         # 0 on the class 255 row
            _col("masked_hectares", pa.float64()),  # 0 on every other row
            _col("resolution_m", pa.float64()),
        ]),
        key=("fire_id", "zone_id", "class_key"),
        foreign_keys={
            "fire_id": ("dim_fire", "fire_id"),
            "zone_id": ("dim_zone", "zone_id"),
            "class_key": ("dim_severity_class", "class_key"),
        },
    ),
    # Phase 11, written by scripts/recovery_series.py
    "fact_recovery": TableSpec(
        pa.schema([
            _col("fire_id", pa.string()),
            _col("zone_id", pa.string()),
            _col("class_key", pa.string()),
            _col("class_id", pa.int64()),
            _col("month", pa.date32()),            # the first of the month
            _col("n_pixels", pa.int64()),
            _col("median_nbr", pa.float64(), nullable=True),         # null = nothing clear
            _col("control_nbr", pa.float64(), nullable=True),
            _col("recovery", pa.float64(), nullable=True),           # also null for class 0
            _col("recovery_adjusted", pa.float64(), nullable=True),
            _col("valid_fraction", pa.float64()),
        ]),
        key=("fire_id", "zone_id", "class_key", "month"),
        foreign_keys={
            "fire_id": ("dim_fire", "fire_id"),
            "zone_id": ("dim_zone", "zone_id"),
            "class_key": ("dim_severity_class", "class_key"),
        },
    ),
}

BATCH_TABLES = ("dim_fire", "dim_severity_class", "dim_zone", "fact_class_area")


# --------------------------------------------------------------------------
# YOU WRITE: 1. DataFrame -> a table that keeps the contract
# --------------------------------------------------------------------------

def conform(df: pd.DataFrame, name: str) -> pa.Table:
    """Check ``df`` against ``TABLES[name]`` and return it as a typed table.

    Rules (the tests check each one)
    --------------------------------
    1. Unknown ``name`` -> ``ValueError`` naming it.
    2. A missing or an extra column -> ``ValueError`` naming the column. Never
       drop or invent one: drift must stop here, not in a dashboard.
    3. Columns come out in schema order, whatever order they came in.
    4. Values that don't fit the declared type (text in ``hectares``, 1.5 in
       ``class_id``) -> ``ValueError`` or ``TypeError``.
    5. A null or NaN in a column with ``nullable=False`` -> ``ValueError``
       naming the column. (Zero hectares is 0.0, not missing.)
    6. Two rows with the same ``key`` -> ``ValueError``.
    7. Rows come out sorted by ``key``, so the order fires ran in can't change
       the file.
    8. The result's schema equals the declared one, with no pandas metadata.
       ``df`` is not modified.

    Hints
    -----
    * ``pa.Table.from_pandas(df, schema=..., preserve_index=False)`` does rules
      3, 4 and 5 for you. It does NOT do rule 2 or rule 6: it drops an extra
      column without a word. Compare the column names yourself, first.
    * Rule 5 is checked only on that path. ``pa.Table.from_arrays`` accepts a
      null in a ``nullable=False`` column: elsewhere in Arrow it is a label.
    * ``table.sort_by([(column, "ascending"), ...])``.
    * ``table.schema.metadata`` should be empty at the end.
      ``table.replace_schema_metadata(None)`` makes sure.
    """
    if name not in TABLES:
        raise ValueError(f"Unknown table name: {name}")
    spec = TABLES[name]

    # Rule 2: check for missing and extra columns (from_pandas would silently
    # drop extras, so this has to come first)
    actual_columns = list(df.columns)
    expected_columns = spec.schema.names
    missing = [col for col in expected_columns if col not in actual_columns]
    if missing:
        raise ValueError(f"Missing columns in {name}: {missing}")
    extra = [col for col in actual_columns if col not in expected_columns]
    if extra:
        raise ValueError(f"Extra columns in {name}: {extra}")

    # Rules 3, 4, 5: reorder, type-check, and reject nulls in non-nullable columns
    table = pa.Table.from_pandas(df, schema=spec.schema, preserve_index=False)

    # Rule 6: duplicate keys
    key = list(spec.key)
    dupes = df[df.duplicated(subset=key, keep=False)]
    if not dupes.empty:
        first = tuple(dupes.iloc[0][key])
        raise ValueError(f"Duplicate key {dict(zip(key, first))} in {name}")

    # Rule 7: sort by key; rule 8: no pandas metadata
    table = table.sort_by([(col, "ascending") for col in key])
    return table.replace_schema_metadata(None)


# --------------------------------------------------------------------------
# YOU WRITE: 2. do the tables join?
# --------------------------------------------------------------------------

def check_foreign_keys(tables: Mapping[str, pa.Table]) -> None:
    """Raise unless every foreign key value exists in its dimension.

    Rules
    -----
    * For each table in ``tables`` and each of its ``foreign_keys``: a value
      absent from the dimension -> ``ValueError`` naming the table, the column
      and at least one bad value.
    * The dimension itself is not in ``tables`` -> ``ValueError`` naming it.
    * A dimension row that no fact uses is fine.

    Why bother: an orphan key raises no error in Power BI. Its hectares land
    under a "(Blank)" fire and the totals still look right.
    """
    for name, table in tables.items():
        spec = TABLES.get(name)
        if spec is None:
            raise ValueError(f"Unknown table: {name}")

        for fk_col, (dim_name, dim_col) in spec.foreign_keys.items():
            if dim_name not in tables:
                raise ValueError(f"Missing dimension table: {dim_name}")
            dim_values = set(tables[dim_name][dim_col].to_pylist())
            bad_values = sorted(set(table[fk_col].to_pylist()) - dim_values)
            if bad_values:
                raise ValueError(f"Foreign key violation in {name}.{fk_col}: {bad_values[:1]}")
