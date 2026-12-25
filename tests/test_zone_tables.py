"""Phase 10 test gates: zones in the star schema and in ``burnsev batch`` (offline).

alpha is the whole synthetic AOI, beta its western 500 m (x < 360505). The zone
borders cut through both: see ``zones_utm`` in conftest.py.
"""
import dataclasses
import json
import logging
import os
import socket
from datetime import datetime, timezone

import geopandas as gpd
import pandas as pd
import pytest

from burnsev.batch import run_batch
from burnsev.cli import main
from burnsev.export import (
    TABLES_PROVENANCE,
    WHOLE_FIRE_ZONE,
    build_tables,
    to_fact_class_area,
    to_fact_zone_area,
    write_tables,
)
from burnsev.output import file_sha256
from burnsev.schema import TABLES
from burnsev.zones import load_zones

NOW = datetime(2026, 12, 23, 20, 0, tzinfo=timezone.utc)
T1, T2, T3, FAR = "06037000100", "06037000200", "06037000300", "06037000900"
MEASURES = ["hectares", "masked_hectares"]


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise RuntimeError("network access attempted in an offline test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture
def runs(batch_configs):
    report = run_batch([batch_configs["alpha"], batch_configs["beta"]], now=NOW)
    assert len(report.runs) == 2, report.failures
    return report.runs


@pytest.fixture
def tracts(zones_file):
    return load_zones(zones_file, "GEOID", name_col="NAMELSAD", zone_type="census_tract")


def warnings_in(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


# ============================================================ to_fact_zone_area

def test_zone_fact_layout(runs, tracts):
    fact = to_fact_zone_area(runs, tracts)
    assert set(fact.columns) == set(TABLES["fact_class_area"].schema.names)
    assert set(fact["fire_id"]) == {"alpha_2025", "beta_2025"}
    assert set(fact["zone_id"]) == {T1, T2, T3}  # not the far one
    assert (fact.groupby(["fire_id", "zone_id"]).size() == 6).all()
    assert (fact["class_key"] == fact["index"] + ":" + fact["class_id"].astype(str)).all()
    assert set(fact["resolution_m"]) == {20.0}


def test_zones_add_up_to_the_whole_fire(runs, tracts, caplog):
    """THE gate: drilling down from fire to tract loses and invents nothing."""
    with caplog.at_level(logging.WARNING, logger="burnsev"):
        by_zone = to_fact_zone_area(runs, tracts)
    whole = to_fact_class_area(runs)
    keys = ["fire_id", "class_id"]
    pd.testing.assert_frame_equal(by_zone.groupby(keys)[MEASURES].sum(), whole.groupby(keys)[MEASURES].sum(),
                                  check_exact=False, rtol=1e-6, atol=1e-6)
    assert warnings_in(caplog) == []


def test_zone_areas_are_the_right_size(runs, tracts):
    """Columns 0..19 of alpha's perimeter are west of x = 360400, plus half of the next one."""
    total = to_fact_zone_area(runs, tracts).groupby(["fire_id", "zone_id"])[MEASURES].sum().sum(axis=1)
    rows = 30  # perimeter rows whose centre is inside, 20 m each
    assert total["alpha_2025", T1] == pytest.approx(20.5 * rows * 0.04, rel=1e-3)
    assert total["beta_2025", T1] == pytest.approx(total["alpha_2025", T1], rel=1e-6)
    assert total["beta_2025", T2] < total["alpha_2025", T2]


def test_zone_fact_warns_when_part_of_a_fire_is_in_no_zone(runs, tracts, caplog):
    with caplog.at_level(logging.WARNING, logger="burnsev"):
        fact = to_fact_zone_area(runs, tracts[tracts["zone_id"] != T3])
    assert set(fact["zone_id"]) == {T1, T2}
    messages = warnings_in(caplog)
    assert len(messages) == 1 and "alpha_2025" in messages[0]  # beta doesn't reach zone 3


def test_zone_fact_when_no_zone_touches_the_fire(runs, tracts, caplog):
    with caplog.at_level(logging.WARNING, logger="burnsev"):
        fact = to_fact_zone_area(runs, tracts[tracts["zone_id"] == FAR])
    assert len(fact) == 0
    assert set(fact.columns) == set(TABLES["fact_class_area"].schema.names)
    assert len(warnings_in(caplog)) == 2


def test_zone_fact_with_a_zone_far_outside_utm(runs, tracts):
    """A national file also has tracts UTM 11N can't draw (this one: Guam)."""
    guam = tracts.iloc[[0]].assign(zone_id="66010950100")
    guam = guam.set_geometry(guam.geometry.translate(xoff=263.4, yoff=-20.6))
    everything = pd.concat([tracts, guam], ignore_index=True)
    pd.testing.assert_frame_equal(to_fact_zone_area(runs, everything), to_fact_zone_area(runs, tracts))


def test_zone_fact_refuses_other_thresholds(runs, tracts):
    custom = runs[0]._replace(config=dataclasses.replace(runs[0].config, thresholds=(0.1, 0.2, 0.3, 0.4)))
    with pytest.raises(ValueError, match="alpha_2025"):
        to_fact_zone_area([runs[1], custom], tracts)


# ============================================================ the tables together

def test_tables_with_zones(runs, tracts, tmp_path):
    """Phase 9's keys and foreign keys still hold, and the zone types don't mix."""
    paths = write_tables(build_tables(runs, tracts), tmp_path)
    fact, dim = pd.read_parquet(paths["fact_class_area"]), pd.read_parquet(paths["dim_zone"])
    dim = dim.set_index("zone_id")
    assert set(dim.index) == {WHOLE_FIRE_ZONE, T1, T2, T3}  # the unused zone is left out
    assert dim.loc[T1, "name"] == "Census Tract 1"
    assert dim.loc[T1, "area_ha"] == pytest.approx(40.8, rel=1e-3)
    assert pd.isna(dim.loc[WHOLE_FIRE_ZONE, "area_ha"])
    joined = fact.merge(dim, left_on="zone_id", right_index=True, validate="many_to_one")
    by_type = joined.groupby(["fire_id", "zone_type"])[MEASURES].sum().sum(axis=1).unstack()
    assert by_type["census_tract"].to_numpy() == pytest.approx(by_type["fire_perimeter"].to_numpy(), rel=1e-6)


def test_no_zone_burns_more_than_its_area(runs, tracts):
    tables = build_tables(runs, tracts)
    burned = tables["fact_class_area"].groupby(["fire_id", "zone_id"])[MEASURES].sum().sum(axis=1)
    area = tables["dim_zone"].set_index("zone_id")["area_ha"]
    for (_, zone_id), ha in burned.drop(WHOLE_FIRE_ZONE, level="zone_id").items():
        assert ha < area[zone_id]


# ============================================================ burnsev batch --zones

def exit_code(argv):
    try:
        return main([str(a) for a in argv])
    except SystemExit as e:
        return e.code


def test_cli_batch_with_zones(batch_configs, zones_file, tmp_path, capsys):
    out = tmp_path / "tables"
    argv = ["batch", batch_configs["alpha"], batch_configs["beta"], "--out", out, "--zones", zones_file]
    assert exit_code(argv) == 0
    assert "zones_census_tract.geojson" in capsys.readouterr().out
    shapes = gpd.read_file(out / "zones_census_tract.geojson")
    dim = pd.read_parquet(out / "dim_zone.parquet").query("zone_type == 'census_tract'")
    assert sorted(shapes["zone_id"]) == sorted(dim["zone_id"]) == [T1, T2, T3]
    record = json.loads((out / TABLES_PROVENANCE).read_text(encoding="utf-8"))
    assert record["zones"] == {"file": zones_file.name, "sha256": file_sha256(zones_file),
                               "id_column": "GEOID", "zone_type": "census_tract"}


def test_cli_bad_zones_fail_before_any_fire_runs(batch_configs, zones_file, tmp_path, monkeypatch, capsys):
    def no_run(*args, **kwargs):
        raise AssertionError("a fire ran before the zones were checked")

    monkeypatch.setattr("burnsev.cli.run_batch", no_run)
    out = tmp_path / "t"
    base = ["batch", batch_configs["alpha"], "--out", out]
    assert exit_code([*base, "--zones", tmp_path / "gone.zip"]) == 2
    assert exit_code([*base, "--zones", zones_file, "--zone-id", "GEOID20"]) == 2
    assert "GEOID20" in capsys.readouterr().err
    assert not os.path.exists(out)
