"""Phase 9 test gates, part 3: batch results -> Parquet tables (offline).

alpha and beta come from ``batch_configs``: every clear pixel is class 4,
about half the perimeter is masked. ``batch`` runs them for real.
"""
import dataclasses
import json
import socket
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest

from burnsev.batch import BatchReport, FireFailure, run_batch
from burnsev.export import (
    PIPELINE_INDEX,
    WHOLE_FIRE_ZONE,
    build_tables,
    build_tables_provenance,
    run_id,
    to_dim_fire,
    to_dim_severity_class,
    to_fact_class_area,
    write_tables,
)
from burnsev.output import package_version
from burnsev.schema import BATCH_TABLES, TABLES, conform
from burnsev.sensitivity import INDEX_SPECS, NOT_MEASURED
from burnsev.severity import CLASS_NAMES, NODATA_CLASS

NOW = datetime(2026, 12, 23, 20, 0, tzinfo=timezone.utc)
FACTS_PER_FIRE = len(CLASS_NAMES) + 1  # + the not-measured row


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise RuntimeError("network access attempted in an offline test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture
def batch(batch_configs):
    report = run_batch([batch_configs["alpha"], batch_configs["beta"]], now=NOW)
    assert len(report.runs) == 2, report.failures
    return report


def with_report(run, **changes):
    """``run`` with a different AreaReport."""
    report = run.result.report._replace(**changes)
    return run._replace(result=run.result._replace(report=report))


# ============================================================ fact_class_area

def test_fact_shape_and_keys(batch):
    fact = to_fact_class_area(batch.runs)
    assert set(fact.columns) == set(TABLES["fact_class_area"].schema.names)
    assert len(fact) == 2 * FACTS_PER_FIRE
    assert set(fact["fire_id"]) == {"alpha_2025", "beta_2025"}
    assert set(fact["zone_id"]) == {WHOLE_FIRE_ZONE}
    assert set(fact["index"]) == {PIPELINE_INDEX}
    assert set(fact["resolution_m"]) == {20.0}
    for _, rows in fact.groupby("fire_id"):
        assert sorted(rows["class_id"]) == [0, 1, 2, 3, 4, NODATA_CLASS]
    assert (fact["class_key"] == fact["index"] + ":" + fact["class_id"].astype(str)).all()


def test_fact_loses_and_double_counts_nothing(batch):
    """THE gate: SUM(hectares) + SUM(masked_hectares) is the fire's Phase 4 total."""
    sums = to_fact_class_area(batch.runs).groupby("fire_id")[["hectares", "masked_hectares"]].sum()
    for run in batch.runs:
        r, got = run.result.report, sums.loc[run.config.name]
        assert got["hectares"] == pytest.approx(sum(r.hectares.values()), abs=1e-9)
        assert got["masked_hectares"] == pytest.approx(r.masked_ha, abs=1e-9)
        assert got.sum() == pytest.approx(r.perimeter_ha, abs=1e-9)
    assert sums.loc["beta_2025"].sum() < sums.loc["alpha_2025"].sum()  # not one report twice


def test_fact_values_sit_on_the_right_rows(batch):
    run = with_report(batch.runs[0], hectares={0: 1.0, 1: 0.0, 2: 3.0, 3: 4.00004, 4: 5.0},
                      masked_ha=6.0, perimeter_ha=19.00004, masked_fraction=6 / 19.00004)
    fact = to_fact_class_area([run]).set_index("class_id")
    assert fact["hectares"].to_dict() == {0: 1.0, 1: 0.0, 2: 3.0, 3: 4.00004, 4: 5.0, NODATA_CLASS: 0.0}
    assert fact["masked_hectares"].to_dict() == {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0, NODATA_CLASS: 6.0}


def test_fact_refuses_other_thresholds(batch):
    run = batch.runs[0]
    custom = run._replace(config=dataclasses.replace(run.config, thresholds=(0.1, 0.2, 0.3, 0.4)))
    with pytest.raises(ValueError, match="alpha_2025"):
        to_fact_class_area([batch.runs[1], custom])


# ============================================================ dimensions

def test_dim_fire(batch):
    dim = to_dim_fire(batch.runs).set_index("fire_id")
    assert dim.loc["alpha_2025", "name"] == "Alpha"
    assert dim.loc["beta_2025", "name"] == "beta_2025"  # no display_name given
    assert (dim.loc["alpha_2025", "biome"], dim.loc["beta_2025", "biome"]) == ("chaparral", "unspecified")
    for run in batch.runs:
        row = dim.loc[run.config.name]
        assert row["start_date"] == run.config.fire_start
        assert row["post_scene_id"] == "SYN_EAST_20250206,SYN_WEST_20250206"
        assert row["area_ha"] == run.result.report.perimeter_ha


def test_renaming_a_fire_does_not_change_its_key(batch):
    run = batch.runs[0]
    renamed = run._replace(config=dataclasses.replace(run.config, display_name="Alpha Complex"))
    assert to_dim_fire([renamed])["fire_id"].tolist() == ["alpha_2025"]
    pd.testing.assert_frame_equal(to_fact_class_area([renamed]), to_fact_class_area([run]))


def test_dim_severity_class_covers_every_index():
    dim = to_dim_severity_class()
    assert set(dim["index"]) == set(INDEX_SPECS)
    assert len(dim) == sum(len(s.class_names) + 1 for s in INDEX_SPECS.values())
    assert dim["class_key"].is_unique


@pytest.mark.parametrize("index", INDEX_SPECS)
def test_dim_severity_class_rows(index):
    spec, dim = INDEX_SPECS[index], to_dim_severity_class()
    rows = dim[dim["index"] == index].sort_values("sort_order")
    n = len(spec.class_names)
    assert rows["sort_order"].tolist() == list(range(n + 1))
    assert rows["class_id"].tolist() == [*range(n), NODATA_CLASS]
    assert rows["name"].tolist() == [*spec.class_names, NOT_MEASURED]
    assert rows["class_key"].tolist() == [f"{index}:{k}" for k in (*range(n), NODATA_CLASS)]
    typed = conform(dim, "dim_severity_class").to_pandas()
    typed = typed[typed["index"] == index].sort_values("sort_order")
    lower, upper = typed["lower"].tolist(), typed["upper"].tolist()
    assert tuple(lower[1:n]) == spec.thresholds and tuple(upper[:n - 1]) == spec.thresholds
    assert all(pd.isna(v) for v in (lower[0], upper[n - 1], lower[n], upper[n]))


# ============================================================ write_tables

def test_written_files_keep_the_contract(batch, tmp_path):
    paths = write_tables(build_tables(batch.runs), tmp_path / "tables")
    assert paths == {name: tmp_path / "tables" / f"{name}.parquet" for name in BATCH_TABLES}
    for name, path in paths.items():
        assert pq.read_schema(path).equals(TABLES[name].schema, check_metadata=False), name


def test_written_keys_join(batch, tmp_path):
    """As a dashboard would: join on the keys, check no row is lost or multiplied."""
    paths = write_tables(build_tables(batch.runs), tmp_path)
    t = {name: pd.read_parquet(p) for name, p in paths.items()}
    fact = t["fact_class_area"]
    joined = (fact.merge(t["dim_fire"], on="fire_id", validate="many_to_one")
              .merge(t["dim_zone"], on="zone_id", validate="many_to_one")
              .merge(t["dim_severity_class"], on="class_key", validate="many_to_one"))
    assert len(joined) == len(fact)
    assert joined["hectares"].sum() == fact["hectares"].sum()


def test_rerun_gives_identical_tables(batch_configs, tmp_path):
    """Another day, another order: same content."""
    good = [batch_configs["alpha"], batch_configs["beta"]]
    first = write_tables(build_tables(run_batch(good, now=NOW).runs), tmp_path / "1")
    later = run_batch(good[::-1], now=NOW + timedelta(days=1))
    second = write_tables(build_tables(later.runs), tmp_path / "2")
    for name in BATCH_TABLES:
        assert pq.read_table(first[name]).equals(pq.read_table(second[name])), name


@pytest.mark.parametrize("breakage", ["schema", "orphan"])
def test_one_bad_table_writes_nothing(batch, tmp_path, breakage):
    tables = build_tables(batch.runs)
    old = write_tables(tables, tmp_path)
    before = {p.name: p.read_bytes() for p in tmp_path.glob("*.parquet")}
    bad = dict(tables)
    bad["dim_fire"] = bad["dim_fire"].assign(area_ha=1.0)  # a visible change, if it were written
    if breakage == "schema":
        bad["fact_class_area"] = bad["fact_class_area"].drop(columns="hectares")
    else:
        bad["fact_class_area"] = bad["fact_class_area"].assign(fire_id="orphan", zone_id=WHOLE_FIRE_ZONE)
        bad["fact_class_area"] = bad["fact_class_area"].drop_duplicates("class_key")
    with pytest.raises(ValueError):
        write_tables(bad, tmp_path)
    assert {p.name: p.read_bytes() for p in tmp_path.glob("*.parquet")} == before
    assert set(before) == {p.name for p in old.values()}


def test_other_files_in_the_folder_survive(batch, tmp_path):
    other = tmp_path / "fact_sensitivity.parquet"  # Phase 8 writes to the same folder
    other.write_bytes(b"phase 8")
    write_tables(build_tables(batch.runs), tmp_path)
    assert other.read_bytes() == b"phase 8"
    assert sorted(p.name for p in tmp_path.glob("*.parquet")) == sorted(
        [other.name, *(f"{n}.parquet" for n in BATCH_TABLES)])
    assert not list(tmp_path.glob("*.tmp")) and not list(tmp_path.glob(".*"))


def test_build_tables_needs_a_run():
    with pytest.raises(ValueError):
        build_tables([])


# ============================================================ provenance

def test_run_id_ignores_when_but_not_what(batch_configs, batch):
    alpha, beta = batch.runs
    again = run_batch([batch_configs["alpha"]], now=NOW + timedelta(days=1)).runs[0]
    assert run_id(alpha) == run_id(again) != run_id(beta)


def test_tables_provenance(batch):
    failure = FireFailure(Path("C:/Users/me/configs/broken.toml"), "ValueError: no")
    report = BatchReport(batch.runs, [failure])
    tables = build_tables(batch.runs)
    got = build_tables_provenance(report, tables)
    ids = {r.config.name: run_id(r) for r in batch.runs}
    both = sorted(ids.values())
    n_classes = sum(len(s.class_names) + 1 for s in INDEX_SPECS.values())
    assert got == {
        "burnsev_version": package_version(),
        "runs": ids,
        "tables": {
            "dim_fire": {"rows": 2, "run_ids": both},
            "dim_severity_class": {"rows": n_classes, "run_ids": []},
            "dim_zone": {"rows": 1, "run_ids": []},
            "fact_class_area": {"rows": 2 * FACTS_PER_FIRE, "run_ids": both},
        },
        "failures": [{"config": "broken.toml", "error": "ValueError: no"}],
    }
    assert json.loads(json.dumps(got)) == got


def test_tables_provenance_lists_only_the_fires_in_the_table(batch):
    tables = build_tables(batch.runs)
    tables["fact_class_area"] = tables["fact_class_area"].query("fire_id == 'beta_2025'")
    got = build_tables_provenance(batch, tables)["tables"]
    beta = run_id(batch.runs[1])
    assert got["fact_class_area"] == {"rows": FACTS_PER_FIRE, "run_ids": [beta]}
    assert len(got["dim_fire"]["run_ids"]) == 2
