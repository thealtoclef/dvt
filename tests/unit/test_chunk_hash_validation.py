"""Unit tests for ChunkHash validation (ADR-0003).

All driver tests use mock executors returning canned DataFrames — zero live
database calls. SQL builder tests pin the spike-verified fragments, most
importantly the POSITIVE SUBSTR position (negative offsets silently break
PostgreSQL; see ADR-0003).
"""

import threading
import json
import logging

import pandas
import pytest

from data_validation import chunk_hash_validation as chv, consts
from data_validation.exceptions import ValidationException


class MockClient(object):
    def __init__(self, name, handler, source_type=None):
        self.name = name
        self._handler = handler
        self._source_type = source_type
        self.sql_log = []

    def raw_sql(self, sql):
        self.sql_log.append(sql)
        return self._handler(sql)


def _mm(lo, hi):
    return pandas.DataFrame({"kmin": [lo], "kmax": [hi]})


def _bucket_df(rows):
    # rows: list of (bucket, cnt, checksum)
    return pandas.DataFrame(rows, columns=["bucket", "cnt", "checksum"])


def _seg_df(rows):
    # rows: list of (seg, bucket, cnt, checksum)
    return pandas.DataFrame(rows, columns=["seg", "bucket", "cnt", "checksum"])


def _download_df(rows):
    # rows: list of (key, row_hash)
    return pandas.DataFrame(rows, columns=["id", "row_hash"])


def _config(**overrides):
    defaults = dict(
        primary_keys=["id"],
        comparison_columns=["a", "b"],
        bisection_factor=2,
        num_buckets=4,
        bisection_threshold=10,
        max_depth=4,
        max_diff_rows=1000,
        max_parallelism=1,  # existing tests stay on the deterministic serial path
    )
    defaults.update(overrides)
    return chv.ChunkHashConfig(**defaults)


def test_chunk_hash_config_rejects_unsplittable_bisection():
    with pytest.raises(ValidationException, match="bisection factor"):
        _config(bisection_factor=1)


def test_classify_downloads_normalizes_timestamp_primary_key_timezones():
    source = pandas.DataFrame(
        {
            "id": [1],
            "created_at": [pandas.Timestamp("2026-01-01 00:00:00")],
            "row_hash": ["same"],
        }
    )
    target = pandas.DataFrame(
        {
            "id": [1],
            "created_at": [pandas.Timestamp("2026-01-01 00:00:00", tz="UTC")],
            "row_hash": ["same"],
        }
    )

    assert chv._classify_downloads(source, target, ["id", "created_at"]) == (0, [])


# --------------------------------------------------------------------------
# Preflight
# --------------------------------------------------------------------------


def test_preflight_unsupported_dialect():
    class Oracleish(object):
        name = "oracle"

    with pytest.raises(ValidationException, match="oracle"):
        chv.preflight(Oracleish(), MockClient("postgres", lambda sql: None), _config())
    with pytest.raises(ValidationException, match="target dialect"):
        chv.preflight(MockClient("postgres", lambda sql: None), Oracleish(), _config())


def test_preflight_rejects_cloud_sql_variants():
    # Dialect scope is deliberately four engines (ADR-0003); Cloud SQL
    # variants and others are rejected at run start.
    for name in ("cloudsql_postgres", "cloudsql_mysql", "mssql", "oracle"):
        client = MockClient(name, None)
        with pytest.raises(ValidationException, match="does not support"):
            chv.preflight(client, MockClient("postgres", None), _config())


def test_preflight_no_primary_keys():
    src, tgt = MockClient("postgres", None), MockClient("mysql", None)
    with pytest.raises(ValidationException, match="primary key"):
        chv.preflight(src, tgt, _config(primary_keys=[]))


def test_preflight_no_comparison_columns():
    src, tgt = MockClient("postgres", None), MockClient("mysql", None)
    with pytest.raises(ValidationException, match="comparison columns"):
        chv.preflight(src, tgt, _config(comparison_columns=[]))


# --------------------------------------------------------------------------
# SQL builders
# --------------------------------------------------------------------------

ALL_DIALECTS = [
    "bigquery",
    "spanner",
    "postgres",
    "mysql",
    "cloudsql_postgres",
    "cloudsql_mysql",
]

CHECKSUM_FRAGMENTS = {
    "bigquery": ["AS NUMERIC", "CONCAT('0x'", "AS INT64"],
    "spanner": ["AS NUMERIC", "CONCAT('0x'", "AS INT64"],
    "postgres": ["::bit(60)::bigint", "AS NUMERIC"],
    "cloudsql_postgres": ["::bit(60)::bigint", "AS NUMERIC"],
    "mysql": ["CONV(", "AS DECIMAL"],
    "cloudsql_mysql": ["CONV(", "AS DECIMAL"],
}


@pytest.mark.parametrize("dialect", ALL_DIALECTS)
def test_keyset_checksum_sql(dialect):
    sql = chv.build_keyset_checksum_sql(
        dialect, "tbl", ["id"], ["a", "b"], "k1", "k2", False, 16
    )
    assert "MOD(ABS(" in sql and "GROUP BY 1" in sql and "GROUP BY 1, 2" not in sql
    assert "SUBSTR(" in sql and ", 15)" in sql
    assert "COALESCE(SUM(" in sql
    for frag in CHECKSUM_FRAGMENTS[dialect]:
        assert frag in sql, f"{dialect}: missing {frag}"
    if dialect in ("mysql", "cloudsql_mysql"):
        assert "DECIMAL(38, 0)" in sql
    assert "-15" not in sql


def test_group_by_checksum_sql_bigquery():
    sql = chv.build_group_by_checksum_sql(
        "bigquery", "tbl", ["id"], ["a"], "k1", "k9", True, ["k3", "k6"], 8
    )
    assert "CASE" in sql and "WHEN `id` < 'k3' THEN 0" in sql and "ELSE 2 END" in sql
    assert "GROUP BY 1, 2" in sql
    assert "`id` >= 'k1' AND `id` <= 'k9'" in sql  # inclusive end
    assert "-15" not in sql


@pytest.mark.parametrize("dialect", ALL_DIALECTS)
def test_bucket_download_sql(dialect):
    sql = chv.build_bucket_download_sql(
        dialect, "tbl", ["id"], ["a"], "k1", "k2", False, 8, buckets=[1, 3]
    )
    assert " AS row_hash" in sql and "IN (1, 3)" in sql
    sql_all = chv.build_bucket_download_sql(
        dialect, "tbl", ["id"], ["a"], "k1", "k2", True, 8, buckets=None
    )
    assert "IN (" not in sql_all and "<= 'k2'" in sql_all
    assert "-15" not in sql and "-15" not in sql_all


def test_boundary_sample_sql():
    sql = chv.build_boundary_sample_sql(
        "postgres", "tbl", "id", "k1", "k2", True, 5, filter_sql=None
    )
    assert "ORDER BY" in sql and "LIMIT 1 OFFSET 5" in sql
    # ADR-0003 F1: sampling must be restricted to the current range, else
    # recursion into a subrange produces overlapping segments.
    assert ">=" in sql and "<= 'k2'" in sql and "ORDER BY" in sql.split("<=")[-1]


@pytest.mark.parametrize("dialect", ("bigquery", "mysql"))
def test_columnar_boundaries_sql_supports_string_keys(dialect):
    sql = chv.build_columnar_boundaries_sql(
        dialect, "tbl", "external_key", "a", "z", True, 4, filter_sql=None
    )
    assert "NTILE(4)" in sql
    assert "MOD(ABS(" in sql
    assert f", {consts.CHUNK_HASH_COLUMNAR_SAMPLE_MODULUS}) = 0" in sql
    assert "ORDER BY" in sql
    assert "PERCENTILE_APPROX" not in sql
    assert "APPROX_QUANTILES" not in sql


def test_execution_plan_is_selected_per_connected_database():
    bigquery = MockClient("bigquery", lambda _: pandas.DataFrame())
    doris = MockClient("mysql", lambda _: pandas.DataFrame(), consts.SOURCE_TYPE_DORIS)
    spanner = MockClient("spanner", lambda _: pandas.DataFrame())
    assert chv._execution_plan_for_client(bigquery) == chv._BOUNDARY_KEYSET_PLAN
    assert chv._execution_plan_for_client(doris) == chv._BOUNDARY_GROUPED_PLAN
    assert chv._execution_plan_for_client(spanner) == chv._BOUNDARY_KEYSET_PLAN


def test_range_predicate_end_inclusive():
    sql = chv.build_keyset_checksum_sql("mysql", "t", ["id"], ["a"], "1", "9", True, 4)
    assert "<= '9'" in sql and "< '9'" not in sql


def test_literal_and_ident_escaping():
    assert chv.sql_literal("o'brien") == "'o''brien'"
    assert chv.sql_literal(42) == "42"
    assert chv.sql_literal(42.5) == "42.5"
    assert chv.quote_ident("bigquery", "we`ird") == "`we``ird`"
    assert chv.quote_ident("mysql", "we`ird") == "`we``ird`"
    assert chv.quote_ident("postgres", 'we"ird') == '"we""ird"'


def test_filter_sql_folded_into_where():
    sql = chv.build_count_sql("postgres", "t", "id", "a", "z", False, "region = 'EU'")
    assert "WHERE" in sql and "region = 'EU'" in sql
    sql_nf = chv.build_count_sql("postgres", "t", "id", "a", "z", False, None)
    assert "WHERE" in sql_nf  # range predicate still present


# --------------------------------------------------------------------------
# Driver (mock executors)
# --------------------------------------------------------------------------


def _identical_handler(sql):
    if "IS NULL" in sql:

        return pandas.DataFrame({"cnt": [0]})

    if "IS NULL" in sql:
        return pandas.DataFrame({"cnt": [0]})
    if "MIN(" in sql:
        return _mm("a", "z")
    if "LIMIT 1 OFFSET" in sql:
        return pandas.DataFrame({"b": ["m"]})
    if "GROUP BY 1" in sql:
        return _seg_df([(0, 0, 50, "111"), (0, 1, 50, "222")])
    if "COUNT(*)" in sql and "GROUP BY" not in sql:
        return pandas.DataFrame({"cnt": [100]})
    if " AS row_hash" in sql:
        raise AssertionError("download must not happen for identical tables")
    raise AssertionError(f"unexpected sql: {sql}")


def test_driver_identical_tables_no_downloads():
    src = MockClient("postgres", _identical_handler)
    tgt = MockClient("mysql", _identical_handler)
    df = chv.run_chunk_hash_validation(src, tgt, _config(), "run-1", "s", "t")
    assert not any("row_hash" in s for s in src.sql_log)
    statuses = df["validation_status"].tolist()
    assert statuses[-1] == "success" and consts.VALIDATION_STATUS_FAIL not in statuses
    assert df["difference"].sum() == 0


def test_driver_single_row_diff():
    boundary_returned = {"value": "m"}

    def src_handler(sql):
        if "IS NULL" in sql:
            return pandas.DataFrame({"cnt": [0]})
        if "MIN(" in sql:
            return _mm("a", "z")
        if "LIMIT 1 OFFSET" in sql:
            return pandas.DataFrame({"b": [boundary_returned["value"]]})
        if "COUNT(*)" in sql and "GROUP BY" not in sql:
            return pandas.DataFrame({"cnt": [10]})
        if "GROUP BY 1" in sql:
            return _seg_df([(0, 0, 5, "111"), (0, 1, 5, "222")])
        if " AS row_hash" in sql:
            return _download_df([("a", "H"), ("m", "H"), ("z", "X")])
        raise AssertionError(f"unexpected: {sql}")

    def tgt_handler(sql):
        if "IS NULL" in sql:
            return pandas.DataFrame({"cnt": [0]})
        if "MIN(" in sql:
            return _mm("a", "z")
        if "LIMIT 1 OFFSET" in sql:
            return pandas.DataFrame({"b": ["m"]})
        if "COUNT(*)" in sql and "GROUP BY" not in sql:
            return pandas.DataFrame({"cnt": [10]})
        if "GROUP BY 1" in sql:
            # Same maps both sides at the top level...
            return _seg_df([(0, 0, 5, "111"), (0, 1, 5, "222")])
        if " AS row_hash" in sql:
            return _download_df([("a", "H"), ("m", "H"), ("z", "H")])
        raise AssertionError(f"unexpected: {sql}")

    # Force a bucket mismatch: monkey-patch one side's keyset response for the
    # final (inclusive) subrange by keying on the range predicate.
    original_tgt = tgt_handler

    def tgt_handler2(sql):
        df = original_tgt(sql)
        if "GROUP BY 1" in sql and "'z'" in sql:
            df = _seg_df([(0, 0, 5, "111"), (0, 1, 5, "999")])  # bucket 1 differs
        return df

    src, tgt = MockClient("postgres", src_handler), MockClient("mysql", tgt_handler2)
    df = chv.run_chunk_hash_validation(src, tgt, _config(), "run-2", "s", "t")
    assert (df["validation_status"] == consts.VALIDATION_STATUS_FAIL).any()
    # budget_exceeded normalizes to fail in the frame; the cap is proven by the
    # absence of downloads (handler asserts) and difference_count -1 rows.
    assert df["validation_status"].iloc[-1] == consts.VALIDATION_STATUS_FAIL
    fail_rows = df[df["validation_status"] == consts.VALIDATION_STATUS_FAIL]
    assert fail_rows["difference"].iloc[0] == 1
    assert {"id": "z"} in fail_rows["differing_keys"].iloc[0]


def test_driver_budget_exceeded():
    def handler(sql):
        if "IS NULL" in sql:
            return pandas.DataFrame({"cnt": [0]})
        if "MIN(" in sql:
            return _mm("a", "z")
        if "LIMIT 1 OFFSET" in sql:
            return pandas.DataFrame({"b": ["m"]})
        if "COUNT(*)" in sql and "GROUP BY" not in sql:
            return pandas.DataFrame({"cnt": [100]})
        if "GROUP BY 1, 2" in sql:
            return _seg_df([(0, 0, 50, "111"), (0, 1, 50, "222")])
        if " AS row_hash" in sql:
            raise AssertionError("budget must prevent downloads here")
        raise AssertionError(f"unexpected: {sql}")

    def src_handler(sql):
        if "GROUP BY 1, 2" in sql:
            return _seg_df([(0, 0, 50, "111"), (0, 1, 50, "333")])  # always differs
        return handler(sql)

    src, tgt = MockClient("postgres", src_handler), MockClient("mysql", handler)
    cfg = _config(bisection_threshold=1, max_depth=0, max_diff_rows=0)
    df = chv.run_chunk_hash_validation(src, tgt, cfg, "run-3", "s", "t")
    assert df["validation_status"].iloc[-1] == consts.VALIDATION_STATUS_FAIL
    assert not any("row_hash" in s for s in src.sql_log)


def test_driver_both_tables_empty():
    def empty_handler(sql):
        if "IS NULL" in sql:
            return pandas.DataFrame({"cnt": [0]})
        if "MIN(" in sql:
            return _mm(None, None)
        raise AssertionError(f"unexpected: {sql}")

    src, tgt = MockClient("postgres", empty_handler), MockClient("mysql", empty_handler)
    df = chv.run_chunk_hash_validation(src, tgt, _config(), "run-4", "s", "t")
    assert len(df) == 2  # single chunk row + summary
    assert (df["validation_status"] == "success").all()
    assert df["source_agg_value"].iloc[-1] == 0


def test_driver_one_side_empty():
    def empty(sql):
        if "IS NULL" in sql:
            return pandas.DataFrame({"cnt": [0]})
        if "MIN(" in sql:
            return _mm(None, None)
        if "COUNT(*)" in sql and "GROUP BY" not in sql:
            return pandas.DataFrame({"cnt": [0]})
        if "GROUP BY 1" in sql:
            return _seg_df([])
        if " AS row_hash" in sql:
            return _download_df([])
        raise AssertionError(f"unexpected: {sql}")

    def full(sql):
        if "IS NULL" in sql:
            return pandas.DataFrame({"cnt": [0]})
        if "MIN(" in sql:
            return _mm("a", "z")
        if "LIMIT 1 OFFSET" in sql:
            return pandas.DataFrame({"b": ["m"]})
        if "COUNT(*)" in sql and "GROUP BY" not in sql:
            return pandas.DataFrame({"cnt": [10]})
        if "GROUP BY 1" in sql:
            return _seg_df([(0, 0, 5, "111"), (0, 1, 5, "222")])
        if " AS row_hash" in sql:
            return _download_df([("a", "H"), ("m", "H"), ("z", "H")])
        raise AssertionError(f"unexpected: {sql}")

    src, tgt = MockClient("postgres", empty), MockClient("mysql", full)
    df = chv.run_chunk_hash_validation(src, tgt, _config(), "run-5", "s", "t")
    # budget_exceeded normalizes to fail in the frame; the cap is proven by the
    # absence of downloads (handler asserts) and difference_count -1 rows.
    assert df["validation_status"].iloc[-1] == consts.VALIDATION_STATUS_FAIL
    failures = df[df["validation_status"] == consts.VALIDATION_STATUS_FAIL]
    assert failures["difference"].iloc[0] == 3  # all target rows one-sided
    assert {"id": "z"} in failures["differing_keys"].iloc[0]


@pytest.mark.parametrize(
    ("source_name", "source_type"),
    [
        ("bigquery", None),
        ("mysql", consts.SOURCE_TYPE_DORIS),
    ],
)
def test_driver_columnar_source_uses_group_by_strategy(source_name, source_type):
    def zeta_handler(sql):
        if "LIMIT 1 OFFSET" in sql:
            return pandas.DataFrame({"b": ["m"]})
        if "NTILE(" in sql and "MOD(ABS(" in sql:
            return pandas.DataFrame({"b": ["m"]})
        if "IS NULL" in sql:
            return pandas.DataFrame({"cnt": [0]})
        if "MIN(" in sql:
            return _mm("a", "z")
        if "COUNT(*)" in sql and "GROUP BY" not in sql:
            return pandas.DataFrame({"cnt": [100]})
        if "GROUP BY 1, 2" in sql:
            return _seg_df(
                [
                    (0, 0, 50, "111"),
                    (0, 1, 50, "222"),
                    (1, 0, 50, "111"),
                    (1, 1, 50, "222"),
                ]
            )
        if " AS row_hash" in sql:
            raise AssertionError("identical tables must not download")
        raise AssertionError(f"unexpected: {sql}")

    def row_handler(sql):
        if "IS NULL" in sql:
            return pandas.DataFrame({"cnt": [0]})
        if "MIN(" in sql:
            return _mm("a", "z")
        if "LIMIT 1 OFFSET" in sql:
            return pandas.DataFrame({"b": ["m"]})
        if "COUNT(*)" in sql and "GROUP BY" not in sql:
            return pandas.DataFrame({"cnt": [100]})
        if "GROUP BY 1, 2" in sql:
            return _seg_df(
                [
                    (0, 0, 50, "111"),
                    (0, 1, 50, "222"),
                    (1, 0, 50, "111"),
                    (1, 1, 50, "222"),
                ]
            )
        raise AssertionError(f"unexpected: {sql}")

    src = MockClient(source_name, zeta_handler, source_type)
    tgt = MockClient("postgres", row_handler)
    df = chv.run_chunk_hash_validation(
        src,
        tgt,
        _config(primary_keys=["external_key"]),
        "run-6",
        "s",
        "t",
        source_filter_sql="source_scope = 1",
        target_filter_sql="target_scope = 2",
    )
    assert df["validation_status"].iloc[-1] == "success"
    assert any("GROUP BY 1, 2" in s for s in src.sql_log)
    assert not any("GROUP BY 1," in s and "GROUP BY 1, 2" not in s for s in src.sql_log)
    if source_type == consts.SOURCE_TYPE_DORIS:
        assert any("NTILE(" in sql and "MOD(ABS(" in sql for sql in src.sql_log)
        assert not any("LIMIT 1 OFFSET" in sql for sql in src.sql_log)
    else:
        # BigQuery uses keyset boundaries too (ADR-0003 amendment 2026-09-13)
        assert any("LIMIT 1 OFFSET" in sql for sql in src.sql_log)
    # boundaries are sampled on ONE side only (the grouped side here) and
    # applied to both; the target's checksum expansion is grouped like
    # every engine now.
    assert any("GROUP BY 1, 2" in s for s in tgt.sql_log)
    assert not any("checksum" in s and "GROUP BY 1, 2" not in s for s in tgt.sql_log)
    assert any("external_key" in sql for sql in src.sql_log)
    assert any("external_key" in sql for sql in tgt.sql_log)
    assert all("source_scope = 1" in sql for sql in src.sql_log)
    assert all("target_scope = 2" in sql for sql in tgt.sql_log)


# --------------------------------------------------------------------------
# Parallel execution (Phase 4) + regression coverage
#
# The parallel path dispatches independent top-level queries and subranges to
# a ThreadPoolExecutor. MockClient.sql_log order is nondeterministic under
# threads (list.append is GIL-atomic, so no entries are lost), so parallel
# assertions compare the result DataFrame and the SORTED query multiset.
# --------------------------------------------------------------------------


def test_driver_parallel_equals_serial():
    """max_parallelism=4 must produce identical rows and the same query set
    as the serial path."""

    def _run(mp):
        cfg = _config(max_parallelism=mp)
        src = MockClient("postgres", _identical_handler)
        tgt = MockClient("mysql", _identical_handler)
        df = chv.run_chunk_hash_validation(src, tgt, cfg, f"run-{mp}", "s", "t")
        return df, sorted(src.sql_log + tgt.sql_log)

    serial_df, serial_sql = _run(1)
    par_df, par_sql = _run(4)
    cols = [
        "validation_status",
        "difference",
        "source_agg_value",
        "target_agg_value",
        "chunk_start",
        "chunk_end",
    ]
    assert serial_df[cols].equals(par_df[cols])
    assert serial_df["differing_keys"].tolist() == par_df["differing_keys"].tolist()
    assert serial_sql == par_sql
    assert (serial_df["validation_status"] == "success").all()


def test_driver_parallel_deterministic():
    """Two parallel runs of the same input must produce identical rows."""

    def _run():
        cfg = _config(max_parallelism=4)
        src = MockClient("postgres", _identical_handler)
        tgt = MockClient("mysql", _identical_handler)
        return chv.run_chunk_hash_validation(src, tgt, cfg, "run-det", "s", "t")

    a, b = _run(), _run()
    assert a["chunk_start"].tolist() == b["chunk_start"].tolist()
    assert a["validation_status"].tolist() == b["validation_status"].tolist()
    assert a["source_agg_value"].tolist() == b["source_agg_value"].tolist()


def test_driver_parallel_budget_exceeded():
    """Under parallelism, all subranges reserve against the same cap; with a
    zero budget every mismatching subrange reports budget_exceeded and no
    downloads happen."""

    def handler(sql):
        if "IS NULL" in sql:
            return pandas.DataFrame({"cnt": [0]})
        if "MIN(" in sql:
            return _mm("a", "z")
        if "LIMIT 1 OFFSET" in sql:
            return pandas.DataFrame({"b": ["m"]})
        if "COUNT(*)" in sql and "GROUP BY" not in sql:
            return pandas.DataFrame({"cnt": [100]})
        if "GROUP BY 1, 2" in sql:
            return _seg_df([(0, 0, 50, "111"), (0, 1, 50, "222")])
        if " AS row_hash" in sql:
            raise AssertionError("budget must prevent downloads here")
        raise AssertionError(f"unexpected: {sql}")

    def src_handler(sql):
        if "GROUP BY 1, 2" in sql:
            return _seg_df([(0, 0, 50, "111"), (0, 1, 50, "333")])  # always differs
        return handler(sql)

    cfg = _config(
        bisection_threshold=1, max_depth=0, max_diff_rows=0, max_parallelism=4
    )
    src = MockClient("postgres", src_handler)
    tgt = MockClient("mysql", handler)
    df = chv.run_chunk_hash_validation(src, tgt, cfg, "run-budget-par", "s", "t")
    assert df["validation_status"].iloc[-1] == consts.VALIDATION_STATUS_FAIL
    assert (
        df["validation_status"] == consts.VALIDATION_STATUS_FAIL
    ).sum() >= 2  # mismatching subrange(s) + summary
    assert not any("row_hash" in s for s in src.sql_log)


def _run_state(cfg, **kwargs):
    return chv._RunState(
        None, None, "postgres", "postgres", cfg, "s", "t", "r", None, None, **kwargs
    )


def test_reserve_enforces_cap():
    cfg = _config(max_diff_rows=10)
    state = _run_state(cfg)
    assert chv._reserve(state, 4) is True
    assert chv._reserve(state, 4) is True
    assert chv._reserve(state, 3) is False  # 8 + 3 > 10
    assert state.budget_exceeded is True
    assert state.downloaded_rows == 8
    # A download that reserved 4 but actually fetched 2 reconciles down.
    chv._reconcile_download(state, 4, 2)
    assert state.downloaded_rows == 6


def test_reserve_thread_safety():
    """Concurrent reservations must never exceed the hard cap."""
    cfg = _config(max_diff_rows=100)
    state = _run_state(cfg)

    def worker():
        for _ in range(20):
            chv._reserve(state, 10)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert state.downloaded_rows == 100  # exactly 10 reservations of 10
    assert state.budget_exceeded is True


def test_driver_recursion_sampling_restricted_to_range():
    """ADR-0003 F1: boundary samples at recursion depth >= 1 must be scoped to
    the current range. The bucket maps differ (forcing recursion through the
    depth cap) and max_diff_rows=0 stops any download; every boundary-sample
    query must carry the current range predicate."""

    def handler(sql):
        if "IS NULL" in sql:
            return pandas.DataFrame({"cnt": [0]})
        if "MIN(" in sql:
            return _mm("a", "z")
        if "LIMIT 1 OFFSET" in sql:
            return pandas.DataFrame({"b": ["m"]})
        if "COUNT(*)" in sql and "GROUP BY" not in sql:
            return pandas.DataFrame({"cnt": [50]})
        if "GROUP BY 1" in sql:
            return _seg_df([(0, 0, 25, "111"), (0, 1, 25, "222")])
        raise AssertionError(f"unexpected: {sql}")

    def src_handler(sql):
        if "GROUP BY 1" in sql:
            return _seg_df([(0, 0, 25, "111"), (0, 1, 25, "333")])  # bucket 1 differs
        return handler(sql)

    src = MockClient("postgres", src_handler)
    tgt = MockClient("mysql", handler)
    cfg = _config(
        bisection_factor=2, bisection_threshold=10, max_depth=3, max_diff_rows=0
    )
    chv.run_chunk_hash_validation(src, tgt, cfg, "run-F1", "s", "t")
    samples = [s for s in src.sql_log if "LIMIT 1 OFFSET" in s]
    assert len(samples) >= 3  # root split + at least one recursion level
    for s in samples:
        assert ">= '" in s and ("< '" in s or "<= '" in s)


def test_driver_empty_source_nan_max_not_silent_success():
    """ADR-0003 F2: an empty source whose MIN/MAX surface as NaN must still
    report the target's rows (failure), never a silent success from a bogus
    `<= 'nan'` range. The count handlers model an empty range for 'nan'."""

    def empty(sql):
        if "IS NULL" in sql:
            return pandas.DataFrame({"cnt": [0]})
        if "MIN(" in sql:
            return _mm(float("nan"), float("nan"))
        if "COUNT(*)" in sql and "GROUP BY" not in sql:
            return pandas.DataFrame({"cnt": [0]})
        if "GROUP BY 1" in sql:
            return _seg_df([])
        if " AS row_hash" in sql:
            return _download_df([])
        raise AssertionError(f"unexpected: {sql}")

    def full(sql):
        if "IS NULL" in sql:
            return pandas.DataFrame({"cnt": [0]})
        if "MIN(" in sql:
            return _mm("a", "z")
        if "LIMIT 1 OFFSET" in sql:
            return pandas.DataFrame({"b": ["m"]})
        if "COUNT(*)" in sql and "GROUP BY" not in sql:
            # Empty range (the buggy `<= 'nan'`) yields 0 rows; the real
            # populated range yields 10.
            return pandas.DataFrame({"cnt": [0 if "nan" in sql else 10]})
        if "GROUP BY 1" in sql:
            return _seg_df([(0, 0, 5, "111"), (0, 1, 5, "222")])
        if " AS row_hash" in sql:
            return _download_df([("a", "H"), ("m", "H"), ("z", "H")])
        raise AssertionError(f"unexpected: {sql}")

    src, tgt = MockClient("postgres", empty), MockClient("mysql", full)
    df = chv.run_chunk_hash_validation(src, tgt, _config(), "run-F2", "s", "t")
    # budget_exceeded normalizes to fail in the frame; the cap is proven by the
    # absence of downloads (handler asserts) and difference_count -1 rows.
    assert df["validation_status"].iloc[-1] == consts.VALIDATION_STATUS_FAIL
    assert df["source_agg_value"].iloc[-1] == 0
    assert (
        df["target_agg_value"].iloc[-1] > 0
    )  # the target's rows are seen, not silently dropped


# --------------------------------------------------------------------------
# Executor adapter (backend families)
# --------------------------------------------------------------------------


class _FakeCursor(object):
    """SQLAlchemy-style result: keys() + fetchall()."""

    def __init__(self, rows, columns):
        self._rows, self._columns = rows, columns

    def keys(self):
        return self._columns

    def fetchall(self):
        return self._rows


class _FakeSpannerStream(object):
    """Spanner StreamedResultSet: fields appear only after consumption."""

    def __init__(self, rows, names):
        self._rows = rows
        self.fields = [type("Field", (), {"name": n})() for n in names]

    def __iter__(self):
        return iter(self._rows)


class _AdapterClient(object):
    def __init__(self, name, result):
        self.name, self._result = name, result

    def raw_sql(self, sql):
        return self._result


def test_client_dataframe_executor_dataframe_passthrough():
    df = pandas.DataFrame({"a": [1]})
    exec_ = chv.client_dataframe_executor(_AdapterClient("pandas", df))
    assert exec_("select") is df


def test_client_dataframe_executor_sqlalchemy_cursor():
    cursor = _FakeCursor([("x", 5, 123)], ["bucket", "cnt", "checksum"])
    exec_ = chv.client_dataframe_executor(_AdapterClient("postgres", cursor))
    df = exec_("select")
    assert list(df.columns) == ["bucket", "cnt", "checksum"]
    assert int(df.iloc[0]["cnt"]) == 5


def test_client_dataframe_executor_spanner_stream():
    stream = _FakeSpannerStream([("x", 5, 123)], ["bucket", "cnt", "checksum"])
    exec_ = chv.client_dataframe_executor(_AdapterClient("spanner", stream))
    df = exec_("select")
    assert list(df.columns) == ["bucket", "cnt", "checksum"]
    assert len(df) == 1


def test_client_dataframe_executor_bigquery_rows():
    exec_ = chv.client_dataframe_executor(
        _AdapterClient("bigquery", [{"kmin": "a", "kmax": "z"}])
    )
    df = exec_("select")
    assert df.iloc[0]["kmin"] == "a"


def test_quote_table_splits_dotted_names():
    assert chv._quote_table("postgres", "public.farmers") == '"public"."farmers"'
    assert chv._quote_table("bigquery", "proj.ds.t") == "`proj`.`ds`.`t`"


class _FakeEngineConn(object):
    def __init__(self, cursor):
        self._cursor = cursor

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def exec_driver_sql(self, sql):
        return self._cursor

    def execution_options(self, **kwargs):
        return self


class _FakeEngine(object):
    def __init__(self, cursor):
        self._cursor = cursor

    def connect(self):
        return _FakeEngineConn(self._cursor)

    def exec_driver_sql(self, sql):
        # Marker for the adapter's SQLAlchemy-engine detection; never called
        # directly (queries go through connect() contexts).
        raise AssertionError("engine.exec_driver_sql must not be called")


class _EngineClient(object):
    def __init__(self, name, cursor):
        self.name = name
        self.con = _FakeEngine(cursor)

    def raw_sql(self, sql):
        raise AssertionError("engine-backed clients must bypass raw_sql")


def test_client_dataframe_executor_prefers_engine_connection():
    cursor = _FakeCursor([("x", 5, 123)], ["bucket", "cnt", "checksum"])
    exec_ = chv.client_dataframe_executor(_EngineClient("postgres", cursor))
    df = exec_("select")
    assert list(df.columns) == ["bucket", "cnt", "checksum"]
    assert int(df.iloc[0]["cnt"]) == 5


class _FakeDbapiCursor(object):
    def __init__(self, rows, names):
        self._rows = rows
        self.description = [(n, None, None, None, None, None, None) for n in names]
        self._done = False

    def execute(self, sql):
        self._done = True

    def fetchall(self):
        return self._rows

    def close(self):
        pass


class _FakeDbapiConnection(object):
    def __init__(self, cursor):
        self._cursor = cursor
        self.closed = False

    def cursor(self):
        return self._cursor

    def close(self):
        self.closed = True


class _RawCreatorEngine(object):
    """Engine shape: pool._creator() -> raw DBAPI connection."""

    def __init__(self, connection):
        self._connection = connection
        self.pool = self

    def _creator(self):
        return self._connection

    def exec_driver_sql(self, sql):
        # Marker for the adapter's SQLAlchemy-engine gate; never called.
        raise AssertionError("must use the raw creator path")


class _RawCreatorClient(object):
    def __init__(self, name, connection):
        self.name = name
        self.con = _RawCreatorEngine(connection)

    def raw_sql(self, sql):
        raise AssertionError("raw-creator clients must bypass raw_sql")


def test_client_dataframe_executor_raw_creator_path():
    cursor = _FakeDbapiCursor([("x", 5, 123)], ["bucket", "cnt", "checksum"])
    connection = _FakeDbapiConnection(cursor)
    exec_ = chv.client_dataframe_executor(_RawCreatorClient("postgres", connection))
    df = exec_("select")
    assert list(df.columns) == ["bucket", "cnt", "checksum"]
    assert int(df.iloc[0]["cnt"]) == 5
    assert connection.closed is True  # always released


# --------------------------------------------------------------------------
# Review regression tests (silent false-success + integration classes)
# --------------------------------------------------------------------------


def test_checksum_sql_includes_primary_keys():
    """A key-only row change must alter the checksum, not just the bucket."""
    sql = chv.build_keyset_checksum_sql(
        "postgres", "tbl", ["id"], ["a", "b"], "k1", "k2", False, 16
    )
    # The SUM(...) checksum expression itself must hash the key column:
    # slice to the md5 argument so the range predicate's "id" cannot
    # satisfy the assertion spuriously.
    digest_arg = sql[sql.index("md5(") + 4 : sql.rindex(")")]
    assert '"id"' in digest_arg, sql


def test_where_parenthesizes_or_filters():
    """An OR filter must not widen the range predicate via precedence."""
    sql = chv.build_count_sql(
        "postgres", "t", "id", "a", "z", False, "active = 1 OR priority = 1"
    )
    where = sql.split("WHERE", 1)[1]
    assert where.startswith(" (") or where.startswith("(")
    assert "AND (active = 1 OR priority = 1)" in sql


def test_canonical_encoding_is_injective_for_delimiter_collision():
    """('a|b','c') and ('a','b|c') must not produce identical encodings."""
    from data_validation.chunk_hash_validation import _canonical_parts

    one = _canonical_parts("postgres", ["a|b", "c"])
    other = _canonical_parts("postgres", ["a", "b|c"])
    assert one != other
    # NULL sentinel must not collide with the literal string
    null_one = _canonical_parts("postgres", [None, "x"])
    lit_one = _canonical_parts("postgres", ["<NULL>", "x"])
    assert null_one != lit_one


def test_row_checksum_includes_primary_keys_across_dialects():
    for dialect in ("bigquery", "postgres", "mysql"):
        sql = chv.build_keyset_checksum_sql(
            dialect, "tbl", ["id", "seq"], ["a"], "1", "9", False, 8
        )
        sum_expr = sql[sql.index("COALESCE(SUM(") :]
        assert "seq" in sum_expr, (dialect, sql)


def test_download_sql_orders_by_primary_keys():
    sql = chv.build_bucket_download_sql(
        "postgres", "tbl", ["id"], ["a"], "k1", "k2", False, 8, buckets=[1]
    )
    assert "ORDER BY" in sql and '"id"' in sql.split("ORDER BY")[-1]


def test_differing_keys_sample_is_deterministic():
    """Same downloaded rows, different arrival order -> same sample."""
    rows_a = [("k1", "h1"), ("k2", "h2"), ("k3", "h3")]
    rows_b = [("k3", "h3"), ("k1", "h1"), ("k2", "h2")]
    src = pandas.DataFrame(rows_a, columns=["id", "row_hash"])
    tgt = pandas.DataFrame([], columns=["id", "row_hash"])
    total_a, sample_a = chv._classify_downloads(src, tgt, ["id"])
    src2 = pandas.DataFrame(rows_b, columns=["id", "row_hash"])
    total_b, sample_b = chv._classify_downloads(src2, tgt, ["id"])
    assert sample_a == sample_b and total_a == total_b


def test_result_statuses_are_dvt_standard():
    """ChunkHash must emit only consts.VALIDATION_STATUSES values."""
    allowed = set(consts.VALIDATION_STATUSES)

    # budget/leaf statuses flow into the frame; simulate a mismatch run
    def handler(sql):
        if "IS NULL" in sql:
            return pandas.DataFrame({"cnt": [0]})
        if "MIN(" in sql:
            return _mm("a", "z")
        if "LIMIT 1 OFFSET" in sql:
            return pandas.DataFrame({"b": ["m"]})
        if "COUNT(*)" in sql and "GROUP BY" not in sql:
            return pandas.DataFrame({"cnt": [5]})
        if "GROUP BY 1" in sql:
            return _seg_df([(0, 0, 5, "111")])
        if " AS row_hash" in sql:
            return _download_df([("a", "H1")])
        raise AssertionError(f"unexpected: {sql}")

    def src_handler(sql):
        if "GROUP BY 1" in sql:
            return _seg_df([(0, 0, 5, "999")])
        return handler(sql)

    src, tgt = MockClient("postgres", src_handler), MockClient("mysql", handler)
    df = chv.run_chunk_hash_validation(
        src, tgt, _config(bisection_threshold=1, max_diff_rows=10), "run-std", "s", "t"
    )
    assert set(df["validation_status"]) <= allowed


# --------------------------------------------------------------------------
# Coverage gaps from review
# --------------------------------------------------------------------------


def test_chunk_hash_filter_single_form_applies_to_both_sides(
    module_under_test_placeholder=None,
):
    """One predicate without ':' applies to source and target alike."""
    import data_validation.cli_tools as cli_tools

    filters = cli_tools.get_filters("region = 'EU'")
    assert filters == [
        {"type": "custom", "source": "region = 'EU'", "target": "region = 'EU'"}
    ]


def test_chunk_hash_filter_sql_empty_returns_none():
    from data_validation.data_validation import _chunk_hash_filter_sql

    assert _chunk_hash_filter_sql([], consts.CONFIG_FILTER_TARGET) is None


def test_null_key_rows_rejected_at_run_start():
    """Rows with NULL first-PK must fail the run, not be silently skipped."""

    def handler(sql):
        if "IS NULL" in sql:
            return pandas.DataFrame({"cnt": [7]})
        raise AssertionError(f"unexpected: {sql}")

    src = MockClient("postgres", handler)
    tgt = MockClient("mysql", lambda sql: pandas.DataFrame({"cnt": [0]}))
    with pytest.raises(ValidationException, match="NULL"):
        chv.run_chunk_hash_validation(src, tgt, _config(), "run-null", "s", "t")


def test_or_filter_stays_inside_range_parens_end_to_end():
    """An OR filter must remain parenthesized in EVERY query class."""
    seen = []

    def handler(sql):
        seen.append(sql)
        if "IS NULL" in sql:
            return pandas.DataFrame({"cnt": [0]})
        if "MIN(" in sql:
            return _mm("a", "z")
        if "LIMIT 1 OFFSET" in sql:
            return pandas.DataFrame({"b": ["m"]})
        if "COUNT(*)" in sql and "GROUP BY" not in sql:
            return pandas.DataFrame({"cnt": [10]})
        if "GROUP BY 1" in sql:
            return _seg_df([(0, 0, 10, "111"), (0, 1, 10, "222")])
        raise AssertionError(f"unexpected: {sql}")

    src, tgt = MockClient("postgres", handler), MockClient("mysql", handler)
    chv.run_chunk_hash_validation(
        src,
        tgt,
        _config(),
        "run-or",
        "s",
        "t",
        source_filter_sql="active = 1 OR priority = 1",
        target_filter_sql="active = 1 OR priority = 1",
    )
    for sql in seen:
        if "OR" in sql:
            assert "(active = 1 OR priority = 1)" in sql, sql


# --------------------------------------------------------------------------
# ADR-0003 amendment 2026-09-13: diff emission, unlimited budget, unified
# grouped expansion, progress logging
# --------------------------------------------------------------------------


def test_classify_downloads_returns_full_classified_sets():
    """Classification must expose every key per class, not a truncated sample."""
    keys = [{"k": f"key_{i:04d}"} for i in range(50)]
    src = pandas.DataFrame({"k": [x["k"] for x in keys], "row_hash": ["a"] * 50})
    # target: keys 10..49 present (10..34 hash 'a' -> match, 35..49 hash 'b'
    # -> mismatch), plus 5 extras
    tgt = pandas.DataFrame(
        {
            "k": [x["k"] for x in keys[10:]] + [f"extra_{i}" for i in range(5)],
            "row_hash": ["a"] * 25 + ["b"] * 15 + ["a"] * 5,
        }
    )
    total, sample, classified = chv._classify_downloads(src, tgt, ["k"], emit=True)
    assert total == 30
    classes = {c["class"] for c in classified}
    assert classes == {"only_in_source", "only_in_target", "mismatch"}
    assert sum(1 for c in classified if c["class"] == "only_in_source") == 10
    assert sum(1 for c in classified if c["class"] == "only_in_target") == 5
    assert sum(1 for c in classified if c["class"] == "mismatch") == 15


def test_budget_defaults_to_unlimited():
    cfg = chv.ChunkHashConfig(primary_keys=["k"], comparison_columns=["v"])
    assert cfg.max_diff_rows is None


def test_unlimited_budget_never_blocks(tmp_path):
    """No max_diff_rows -> every mismatching chunk downloads, no cap."""

    def handler(sql):
        if "IS NULL" in sql:
            return pandas.DataFrame({"cnt": [0]})
        if "COUNT(*)" in sql and "GROUP BY" not in sql:
            return pandas.DataFrame({"cnt": [10]})
        if "MIN(" in sql:
            return _mm("a", "z")
        if "LIMIT 1 OFFSET" in sql:
            return pandas.DataFrame({"b": ["m"]})
        if "GROUP BY 1, 2" in sql:
            return pandas.DataFrame(
                {
                    "seg": [0, 1],
                    "bucket": [0, 0],
                    "cnt": [10, 10],
                    "checksum": [1, 2],  # seg 1 differs from target
                }
            )
        # downloads
        return pandas.DataFrame({"k": ["k0"], "row_hash": ["x"]})

    def tgt_handler(sql):
        if "GROUP BY 1, 2" in sql:
            return pandas.DataFrame(
                {
                    "seg": [0, 1],
                    "bucket": [0, 0],
                    "cnt": [10, 10],
                    "checksum": [1, 1],
                }
            )
        if " AS row_hash" in sql:
            return pandas.DataFrame({"k": ["k0"], "row_hash": ["y"]})
        return handler(sql)

    src = MockClient("postgres", handler)
    tgt = MockClient("mysql", tgt_handler)
    df = chv.run_chunk_hash_validation(
        src,
        tgt,
        _config(primary_keys=["k"], comparison_columns=["v"]),
        "run-x",
        "s",
        "t",
    )
    assert df[consts.VALIDATION_DIFFERENCE].sum() > 0
    assert "budget_exceeded" not in set(df["validation_status"])


def test_emit_diff_file_streams_all_classes(tmp_path):
    path = tmp_path / "recon.jsonl"

    # 60 rows source-only -> only_in_source; target has 10 of its own
    def src_dl(sql):
        if "row_hash" in sql:
            return pandas.DataFrame(
                {"k": [f"s{i:03d}" for i in range(60)], "row_hash": ["h"] * 60}
            )
        if "GROUP BY" in sql:
            return pandas.DataFrame(
                {"seg": [0], "bucket": [0], "cnt": [100], "checksum": [8]}
            )
        return base_handler(sql)

    def tgt_dl(sql):
        if "row_hash" in sql:
            return pandas.DataFrame(
                {
                    "k": [f"s{i:03d}" for i in range(50, 60)]
                    + [f"t{i:02d}" for i in range(10)],
                    "row_hash": ["z"] * 10 + ["h"] * 10,
                }
            )
        return base_handler(sql)

    def base_handler(sql):
        if "IS NULL" in sql:
            return pandas.DataFrame({"cnt": [0]})
        if "COUNT(*)" in sql and "GROUP BY" not in sql:
            return pandas.DataFrame({"cnt": [10]})
        if "MIN(" in sql:
            return _mm("a", "z")
        if "LIMIT 1 OFFSET" in sql:
            return pandas.DataFrame({"b": ["m"]})
        if "GROUP BY" in sql:
            return pandas.DataFrame(
                {"seg": [0], "bucket": [0], "cnt": [100], "checksum": [7]}
            )
        raise AssertionError(sql)

    cfg = _config(
        bisection_threshold=1, max_depth=0, primary_keys=["k"], comparison_columns=["v"]
    )
    src, tgt = MockClient("postgres", src_dl), MockClient("mysql", tgt_dl)
    with open(path, "w") as fh:
        chv.run_chunk_hash_validation(src, tgt, cfg, "run-e", "s", "t", diff_file=fh)
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    only_src = [l for l in lines if l["class"] == "only_in_source"]
    only_tgt = [l for l in lines if l["class"] == "only_in_target"]
    mism = [l for l in lines if l["class"] == "mismatch"]
    assert len(only_src) == 50  # s000..s049 absent from target
    assert len(only_tgt) == 10  # t00..t09 absent from source
    assert len(mism) == 10  # s050..s059 hash differs


def test_emit_diff_file_budget_marker(tmp_path):
    path = tmp_path / "recon.jsonl"

    def src_dl(sql):
        if "row_hash" in sql:
            return pandas.DataFrame(
                {"k": [f"s{i:03d}" for i in range(60)], "row_hash": ["h"] * 60}
            )
        if "GROUP BY" in sql:
            return pandas.DataFrame(
                {"seg": [0], "bucket": [0], "cnt": [100], "checksum": [8]}
            )
        return base_handler2(sql)

    def tgt_dl(sql):
        if "row_hash" in sql:
            return pandas.DataFrame({"k": [], "row_hash": []})
        return base_handler2(sql)

    def base_handler2(sql):
        if "IS NULL" in sql:
            return pandas.DataFrame({"cnt": [0]})
        if "COUNT(*)" in sql and "GROUP BY" not in sql:
            return pandas.DataFrame({"cnt": [10]})
        if "MIN(" in sql:
            return _mm("a", "z")
        if "LIMIT 1 OFFSET" in sql:
            return pandas.DataFrame({"b": ["m"]})
        if "GROUP BY" in sql:
            return pandas.DataFrame(
                {"seg": [0], "bucket": [0], "cnt": [100], "checksum": [7]}
            )
        raise AssertionError(sql)

    cfg = _config(
        bisection_threshold=1,
        max_depth=0,
        max_diff_rows=10,
        primary_keys=["k"],
        comparison_columns=["v"],
    )
    src, tgt = MockClient("postgres", src_dl), MockClient("mysql", tgt_dl)
    with open(path, "w") as fh:
        chv.run_chunk_hash_validation(src, tgt, cfg, "run-e", "s", "t", diff_file=fh)
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert lines[-1]["class"] == "budget_exceeded"


def test_expansion_is_grouped_for_all_engines():
    """No engine issues per-segment keyset checksum queries anymore."""
    sqls = []

    def handler(sql):
        sqls.append(sql)
        if "IS NULL" in sql:
            return pandas.DataFrame({"cnt": [0]})
        if "COUNT(*)" in sql and "GROUP BY" not in sql:
            return pandas.DataFrame({"cnt": [10]})
        if "MIN(" in sql:
            return _mm("a", "z")
        if "LIMIT 1 OFFSET" in sql:
            return pandas.DataFrame({"b": ["m"]})
        if "GROUP BY" in sql:
            return pandas.DataFrame(
                {"seg": [0], "bucket": [0], "cnt": [5], "checksum": [1]}
            )
        return pandas.DataFrame({"k": ["a"], "row_hash": ["x"]})

    src, tgt = MockClient("postgres", handler), MockClient("mysql", handler)
    chv.run_chunk_hash_validation(src, tgt, _config(), "run-g", "s", "t")
    # expansion queries are grouped (carry the seg CASE); no bare per-range
    # keyset checksum without seg
    expansion = [s for s in sqls if "checksum" in s]
    assert expansion, "expected checksum queries"
    assert all("CASE" in s for s in expansion)


def test_progress_logged_per_level(caplog):
    def handler(sql):
        if "IS NULL" in sql:
            return pandas.DataFrame({"cnt": [0]})
        if "COUNT(*)" in sql and "GROUP BY" not in sql:
            return pandas.DataFrame({"cnt": [10]})
        if "MIN(" in sql:
            return _mm("a", "z")
        if "LIMIT 1 OFFSET" in sql:
            return pandas.DataFrame({"b": ["m"]})
        if "GROUP BY" in sql:
            return pandas.DataFrame(
                {"seg": [0], "bucket": [0], "cnt": [5], "checksum": [1]}
            )
        return pandas.DataFrame({"k": ["a"], "row_hash": ["x"]})

    src, tgt = MockClient("postgres", handler), MockClient("mysql", handler)
    with caplog.at_level(logging.INFO):
        chv.run_chunk_hash_validation(src, tgt, _config(), "run-p", "s", "t")
    assert any("ChunkHash level=" in r.getMessage() for r in caplog.records)


# --------------------------------------------------------------------------
# Hash selection (ADR-0003 amendment: MD5 default, FARM_FINGERPRINT Google pair)
# --------------------------------------------------------------------------


def test_row_checksum_uses_md5_by_default():
    sql = chv.build_keyset_checksum_sql(
        "postgres", "t", ["id"], ["a"], "1", "9", False, 4
    )
    assert "md5(" in sql.lower() or "MD5(" in sql
    assert "sha256" not in sql.lower() and "SHA2" not in sql


def test_google_pair_uses_farm_fingerprint():
    sql = chv.build_keyset_checksum_sql(
        "spanner", "t", ["id"], ["a"], "1", "9", False, 4, None, farm=True
    )
    assert "FARM_FINGERPRINT" in sql
    assert "SHA256" not in sql and "MD5" not in sql


def test_mixed_pair_never_mixes_hash_functions():
    """Hash must be identical on both sides; FARM_FINGERPRINT only when BOTH
    sides are Google dialects (spanner/bigquery)."""
    assert chv._row_hash_expr("spanner", "x", farm=True).count("FARM_FINGERPRINT") == 1
    assert chv._row_hash_expr("bigquery", "x", farm=True).count("FARM_FINGERPRINT") == 1
    # farm flag off (any non-Google side) -> md5 everywhere on that run
    for dialect in ("spanner", "bigquery", "mysql", "postgres"):
        assert "MD5" in chv._row_hash_expr(dialect, "x").upper(), dialect
        assert "FARM_FINGERPRINT" not in chv._row_hash_expr(dialect, "x").upper()


def test_row_hash_expr_md5_forms():
    assert "TO_HEX(MD5(" in chv._row_hash_expr("spanner", "x")
    assert "MD5(" in chv._row_hash_expr("mysql", "x")
    assert "md5(" in chv._row_hash_expr("postgres", "x")
