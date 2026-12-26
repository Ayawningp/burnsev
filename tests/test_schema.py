"""Phase 9 test gates, part 1: the table contract (offline, no rasters)."""
import datetime as dt

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from burnsev.schema import TABLES, check_foreign_keys, conform


def frames():
    """A minimal, valid set of tables: one fire, two classes."""
    return {
        "dim_fire": pd.DataFrame([{
            "fire_id": "a_2025", "name": "A", "start_date": dt.date(2025, 1, 7),
            "post_scene_id": "S1,S2", "area_ha": 30.0, "biome": "chaparral"}]),
        "dim_severity_class": pd.DataFrame([
            {"class_key": "x:0", "class_id": 0, "index": "x", "name": "low",
             "lower": None, "upper": 0.1, "sort_order": 0},
            {"class_key": "x:1", "class_id": 1, "index": "x", "name": "high",
             "lower": 0.1, "upper": None, "sort_order": 1}]),
        "dim_zone": pd.DataFrame([{"zone_id": "z", "zone_type": "t", "name": "Z", "area_ha": 40.0}]),
        "fact_class_area": pd.DataFrame([
            {"fire_id": "a_2025", "zone_id": "z", "class_key": f"x:{k}", "class_id": k,
             "index": "x", "hectares": ha, "masked_hectares": 0.0, "resolution_m": 20.0}
            for k, ha in ((0, 10.0), (1, 20.0))]),
        "fact_recovery": pd.DataFrame([
            {"fire_id": "a_2025", "zone_id": "z", "class_key": f"x:{k}", "class_id": k,
             "month": dt.date(2025, 3, 1), "n_pixels": 9, "median_nbr": 0.2, "control_nbr": 0.5,
             "recovery": r, "recovery_adjusted": r, "valid_fraction": 1.0}
            for k, r in ((0, None), (1, 0.4))]),
    }


def conformed(**changes):
    return {name: conform(df, name) for name, df in {**frames(), **changes}.items()}


# ============================================================ conform

@pytest.mark.parametrize("name", TABLES)
def test_conform_gives_the_declared_schema(name):
    table = conform(frames()[name], name)
    assert isinstance(table, pa.Table)
    assert table.schema.equals(TABLES[name].schema, check_metadata=False)
    assert not table.schema.metadata, "pandas metadata left in the schema"
    assert table.num_rows == len(frames()[name])


def test_conform_unknown_table():
    with pytest.raises(ValueError, match="fact_nope"):
        conform(pd.DataFrame({"a": [1]}), "fact_nope")


def test_conform_missing_column():
    with pytest.raises(ValueError, match="hectares"):
        conform(frames()["fact_class_area"].drop(columns="hectares"), "fact_class_area")


def test_conform_missing_nullable_column():
    """Nullable means the values may be null, not that the column may be absent."""
    with pytest.raises(ValueError, match="upper"):
        conform(frames()["dim_severity_class"].drop(columns="upper"), "dim_severity_class")


def test_conform_extra_column():
    with pytest.raises(ValueError, match="fraction"):
        conform(frames()["fact_class_area"].assign(fraction=0.5), "fact_class_area")


def test_conform_reorders_columns():
    df = frames()["fact_class_area"]
    assert conform(df[df.columns[::-1]], "fact_class_area").equals(conform(df, "fact_class_area"))


@pytest.mark.parametrize("column, values", [("hectares", ["lots", "few"]), ("class_id", [0.5, 1.5])])
def test_conform_wrong_type(column, values):
    df = frames()["fact_class_area"].assign(**{column: values})
    with pytest.raises((ValueError, TypeError)):
        conform(df, "fact_class_area")


@pytest.mark.parametrize("name, column, bad", [
    ("fact_class_area", "hectares", np.nan),
    ("fact_class_area", "fire_id", None),
    ("dim_fire", "biome", None),
])
def test_conform_null_where_not_allowed(name, column, bad):
    df = frames()[name]
    df.loc[0, column] = bad
    with pytest.raises(ValueError, match=column):
        conform(df, name)


def test_conform_allows_null_bounds():
    table = conform(frames()["dim_severity_class"], "dim_severity_class")
    assert table["lower"].to_pylist() == [None, 0.1]
    assert table["upper"].to_pylist() == [0.1, None]


@pytest.mark.parametrize("name", TABLES)
def test_conform_duplicate_key(name):
    df = frames()[name]
    with pytest.raises(ValueError):
        conform(pd.concat([df, df.iloc[[0]]], ignore_index=True), name)


def test_conform_same_class_in_two_fires_is_not_a_duplicate():
    df = frames()["fact_class_area"]
    both = pd.concat([df, df.assign(fire_id="b_2025")], ignore_index=True)
    assert conform(both, "fact_class_area").num_rows == 4


def test_conform_sorts_by_key():
    df = frames()["fact_class_area"]
    both = pd.concat([df.assign(fire_id="b_2025"), df], ignore_index=True)
    shuffled = both.iloc[[2, 0, 3, 1]]  # its index is shuffled too
    table = conform(shuffled, "fact_class_area")
    assert table["fire_id"].to_pylist() == ["a_2025", "a_2025", "b_2025", "b_2025"]
    assert table["class_key"].to_pylist() == ["x:0", "x:1"] * 2
    assert table["hectares"].to_pylist() == [10.0, 20.0] * 2
    assert table.equals(conform(both, "fact_class_area"))


def test_conform_does_not_modify_the_frame():
    df = frames()["fact_class_area"].iloc[::-1]
    before = df.copy(deep=True)
    conform(df, "fact_class_area")
    pd.testing.assert_frame_equal(df, before)


# ============================================================ check_foreign_keys

def test_foreign_keys_ok():
    assert check_foreign_keys(conformed()) is None


@pytest.mark.parametrize("column", ["fire_id", "zone_id", "class_key"])
def test_foreign_key_orphan(column):
    fact = frames()["fact_class_area"]
    fact.loc[1, column] = "orphan"
    with pytest.raises(ValueError, match="orphan") as err:
        check_foreign_keys(conformed(fact_class_area=fact))
    assert "fact_class_area" in str(err.value) and column in str(err.value)


def test_foreign_key_dimension_missing():
    tables = conformed()
    del tables["dim_zone"]
    with pytest.raises(ValueError, match="dim_zone"):
        check_foreign_keys(tables)


def test_unused_dimension_rows_are_fine():
    fact = frames()["fact_class_area"].iloc[[0]]
    check_foreign_keys(conformed(fact_class_area=fact))


def test_dimensions_alone_are_fine():
    tables = conformed()
    del tables["fact_class_area"], tables["fact_recovery"]
    check_foreign_keys(tables)
