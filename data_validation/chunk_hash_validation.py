"""ChunkHash validation: cross-database table diff with warehouse-side compute.

Implements ADR-0003 (reladiff-inspired, see the amendment section there):
boundary-sampled key-range segments, per-segment bucket checksums computed
entirely inside the databases, recursive bisection into mismatched segments,
and bucket-filtered row downloads below the threshold. The container never
holds more than one segment's worth of (key, hash) rows.

Execution strategies: the BigQuery side expands a range with ONE
grouped query (CASE-assigned segments); row-store sides (Spanner, PostgreSQL,
MySQL) use per-range keyset queries. Both produce identical bucket
maps ``{bucket: (count, checksum)}``, so comparison is strategy-agnostic and
the two sides may use different strategies in the same run.

SQL fragment invariants (spike-verified; do not change unilaterally):
- SUBSTR(md5_hex, 1, 15) = leading 60 bits of the MD5 digest as an exact
  integer (FARM_FINGERPRINT runs bypass SUBSTR -- the digest is already
  INT64).
  POSITIVE position only: PostgreSQL substr() with a negative start returns
  the whole string and silently breaks cross-dialect equality.
- Cast to NUMERIC/DECIMAL before SUM: exact arithmetic, no dialect-dependent
  overflow.
- COALESCE(..., 0) inside the aggregate so empty ranges compare equal.

PostgreSQL requires the pgcrypto extension for DIGEST(); create it once per
database: ``CREATE EXTENSION IF NOT EXISTS pgcrypto;``.

Single key column note: range predicates apply to the FIRST primary key
column; additional key columns participate in the key hash (bucketing) only.

Parallel execution: with max_parallelism > 1 the independent top-level work
(boundary sampling, per-side keyset checksums, and subrange resolution) is
dispatched to a ThreadPoolExecutor. Workers never re-enter the pool, and
results are joined in submission order, so output is deterministic. The
max_diff_rows budget is enforced atomically (reserve-then-reconcile).
"""

from __future__ import annotations

import datetime
import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, InvalidOperation
from numbers import Integral, Real
from typing import Callable, NamedTuple

import pandas

from data_validation import consts, exceptions
from third_party.ibis.ibis_addon.operations import HASH_SUM_HEXDIGITS

# Tier-1 dialect registry (ADR-0003). Adding a dialect = SQL fragments below
# + an entry here + a spike proving checksum equality. Scope is deliberately
# four dialects only: BigQuery, Spanner, Postgres, MySQL (no MSSQL, Oracle,
# or Cloud SQL variants).
_HASHSUM_SUPPORTED_BACKENDS = frozenset({"bigquery", "spanner", "postgres", "mysql"})

_ZETASQL_BACKENDS = frozenset({"bigquery", "spanner"})

# Each side chooses one execution plan at run start. The plan keeps range
# expansion and boundary derivation coupled so a physical database does not
# accidentally inherit an incompatible row-store step.
_STRATEGY_GROUP_BY = "group_by"
_STRATEGY_KEYSET = "keyset"


class _ExecutionPlan(NamedTuple):
    range_expansion: str


_BOUNDARY_KEYSET_PLAN = _ExecutionPlan(_STRATEGY_KEYSET)
_BOUNDARY_GROUPED_PLAN = _ExecutionPlan(_STRATEGY_GROUP_BY)
# Boundary derivation is the only engine-keyed step left (ADR-0003 amendment
# 2026-09-13): grouped/native boundaries only where the deployment's
# per-query memory limits make global-sort/NTILE-shaped derivation
# infeasible (observed on the test Doris cluster; a deployment property,
# not a Doris property).
_EXECUTION_PLAN_BY_SOURCE_TYPE = {
    consts.SOURCE_TYPE_DORIS: _BOUNDARY_GROUPED_PLAN,
}


def _execution_plan_for_client(client):
    """Return the complete execution plan for one connected data source."""
    source_type = getattr(client, "_source_type", None)
    if source_type is None and getattr(client, "name", None) == "bigquery":
        source_type = consts.SOURCE_TYPE_BIGQUERY
    return _EXECUTION_PLAN_BY_SOURCE_TYPE.get(source_type, _BOUNDARY_KEYSET_PLAN)


RESULT_COLUMNS = [
    "run_id",
    "source_table_name",
    "target_table_name",
    "validation_type",
    "chunk_start",
    "chunk_end",
    "source_rows",
    "target_rows",
    "difference_count",
    "differing_keys",
    "validation_status",
]

VALIDATION_TYPE_CHUNK_HASH = "ChunkHash"


class ChunkHashConfig(object):
    """Configuration for a ChunkHash validation run.

    Args:
        primary_keys: one or more key columns; ranges are cut on the first.
        comparison_columns: columns hashed into the row checksum.
        bisection_factor: sub-segments per expansion.
        num_buckets: intra-segment hash buckets (MOD of key hash).
        bisection_threshold: row count at/under which a mismatching segment
            is downloaded and diffed locally.
        max_depth: bisection recursion cap (reladiff-style cores omit one; we require it).
        max_diff_rows: optional discovery cap on differences found (None =
            unlimited; on trip the run stops and the diff file ends with a
            terminal marker).
    """

    def __init__(
        self,
        primary_keys,
        comparison_columns,
        bisection_factor=32,
        num_buckets=16,
        bisection_threshold=16000,
        max_depth=8,
        # None = unlimited (reladiff parity): with streaming diff emission
        # nothing accumulates in memory, so there is no memory justification
        # for a cap. Set --max-diff-rows to opt into a discovery limit.
        max_diff_rows=None,
        max_parallelism=4,
    ):
        self.primary_keys = list(primary_keys)
        self.comparison_columns = list(comparison_columns)
        self.bisection_factor = int(bisection_factor)
        if self.bisection_factor <= 1:
            raise exceptions.ValidationException(
                "ChunkHash bisection factor must be greater than 1."
            )
        self.num_buckets = int(num_buckets)
        self.bisection_threshold = int(bisection_threshold)
        self.max_depth = int(max_depth)
        self.max_diff_rows = None if max_diff_rows is None else int(max_diff_rows)
        self.max_parallelism = max(1, int(max_parallelism))


def preflight(source_client, target_client, config):
    """Fail fast on unsupported dialects or missing configuration.

    No fallback: the caller is told to use row validation instead.
    """
    for role, client in (("source", source_client), ("target", target_client)):
        name = getattr(client, "name", None)
        if name not in _HASHSUM_SUPPORTED_BACKENDS:
            raise exceptions.ValidationException(
                f"ChunkHash validation does not support {role} dialect "
                f"'{name}'. Supported: {sorted(_HASHSUM_SUPPORTED_BACKENDS)}. "
                "Use row validation for this engine."
            )
    if not config.primary_keys:
        raise exceptions.ValidationException(
            "ChunkHash validation requires at least one primary key column. "
            "Use row validation for keyless tables."
        )
    if not config.comparison_columns:
        raise exceptions.ValidationException(
            "ChunkHash validation requires explicit comparison columns."
        )


# --------------------------------------------------------------------------
# SQL builders -- pure functions, no I/O. dialect = backend .name string.
# --------------------------------------------------------------------------


def _is_zetasql(dialect):
    return dialect in _ZETASQL_BACKENDS


def quote_ident(dialect, ident):
    if _is_zetasql(dialect) or dialect.startswith(("mysql", "cloudsql_mysql")):
        return "`" + ident.replace("`", "``") + "`"
    return '"' + ident.replace('"', '""') + '"'


def _quote_table(dialect, table):
    """Quote a possibly dotted table name: each part quoted separately.

    'public.farmers' must become "public"."farmers", not "public.farmers".
    """
    return ".".join(quote_ident(dialect, part) for part in table.split("."))


def sql_literal(value):
    if isinstance(value, Real) and not isinstance(value, bool):
        return str(value)
    return "'" + str(value).replace("'", "''") + "'"


def _string_type(dialect):
    return (
        "STRING"
        if _is_zetasql(dialect)
        else (
            "TEXT" if dialect.startswith(("postgres", "cloudsql_postgres")) else "CHAR"
        )
    )


def _encode_part(value):
    """Injective encoding of one column value: '<len>:<escaped>'.

    The delimiter ':' is doubled in the value, so encoding is reversible:
    ('a:b','c') and ('a','b:c') differ, and None (SQL NULL) encodes as '-1:'
    which no string produces (len is never negative).
    """
    if value is None:
        return "-1:"
    text = str(value)
    return f"{len(text)}:{text.replace(':', '::')}"


def _canonical_parts(dialect, columns):
    """Python mirror of the SQL canonical encoding (see _canonical_sql).

    Exposed for tests to prove injectivity of the encoding both sides use.
    """
    return [_encode_part(c) for c in columns]


def _canonical(dialect, columns):
    """Injective SQL canonical string: length-prefixed '|'-joined parts.

    Each column contributes CONCAT(LENGTH(...), ':', REPLACE(...)) over its
    COALESCE'd string cast, so values containing '|' or ':' cannot collide
    with differently-split tuples and NULL is distinguishable.
    """
    parts = [
        f"CONCAT(CAST(LENGTH(COALESCE(CAST({quote_ident(dialect, c)} AS {_string_type(dialect)}), '')) AS {_string_type(dialect)}), ':', REPLACE(COALESCE(CAST({quote_ident(dialect, c)} AS {_string_type(dialect)}), ''), ':', '::'))"
        for c in columns
    ]
    return "CONCAT(" + ", '|', ".join(parts) + ")"


def _row_hash_columns(primary_keys, comparison_columns):
    """Columns hashed into every row checksum: PKs first, then comparisons.

    Primary keys MUST be inside the checksum (not only the bucket number):
    otherwise a key-only change whose old/new keys hash to the same bucket
    keeps count and checksum identical and is silently reported as success.
    """
    keys = [k for k in primary_keys if k not in comparison_columns]
    return keys + list(comparison_columns)


_GOOGLE_PAIR_BACKENDS = frozenset({"bigquery", "spanner"})


def _is_google_dialect(dialect):
    return dialect in _GOOGLE_PAIR_BACKENDS


def _row_hash_expr(dialect, expr, farm=False):
    """Per-row hash digest of a string expression.

    Hash selection is a per-RUN property decided from BOTH sides:
    FARM_FINGERPRINT when both sides are Google dialects (engine-native,
    fastest, comparable only Google-to-Google); MD5 otherwise (portable
    across Spanner/MySQL/Doris/Postgres/BigQuery). `farm` must be the
    same on both sides of a run -- mixing kinds is a correctness bug.
    """
    if farm:
        return f"FARM_FINGERPRINT({expr})"
    if _is_zetasql(dialect):
        return f"TO_HEX(MD5({expr}))"
    if dialect.startswith(("postgres", "cloudsql_postgres")):
        return f"md5({expr})"
    return f"MD5({expr})"


def _hash_int(dialect, expr, farm=False):
    """Per-row int: hash-derived digits, as exact numeric.

    Leading HASH_SUM_HEXDIGITS hex chars of the MD5 hex digest (60 bits,
    exact in every engine's widest integer/decimal). Position is POSITIVE;
    negative offsets are wrong in PostgreSQL (returns the whole string).
    """
    if farm:
        # FARM_FINGERPRINT is already an INT64: use it directly.
        return _row_hash_expr(dialect, expr, farm=True)
    pos, width = 1, HASH_SUM_HEXDIGITS
    if _is_zetasql(dialect):
        return f"CAST(CONCAT('0x', SUBSTR({_row_hash_expr(dialect, expr)}, {pos}, {width})) AS INT64)"
    if dialect.startswith(("postgres", "cloudsql_postgres")):
        return f"('x' || SUBSTR({_row_hash_expr(dialect, expr)}, {pos}, {width}))::bit(60)::bigint"
    return f"CAST(CONV(SUBSTR({_row_hash_expr(dialect, expr)}, {pos}, {width}), 16, 10) AS DECIMAL(38, 0))"


def _checksum_sum(dialect, expr, farm=False):
    """COALESCE(SUM(hash_int), 0) -- exact, empty-safe segment checksum."""
    if dialect.startswith(("mysql", "cloudsql_mysql")):
        # hash_int is already DECIMAL; SUM(DECIMAL) is exact in MySQL.
        return f"COALESCE(SUM({_hash_int(dialect, expr, farm)}), 0)"
    return f"COALESCE(SUM(CAST({_hash_int(dialect, expr, farm)} AS NUMERIC)), 0)"


def _bucket_expr(dialect, key_columns, num_buckets, farm=False):
    key_canon = _canonical(dialect, key_columns)
    return f"MOD(ABS({_hash_int(dialect, key_canon, farm)}), {num_buckets})"


def _range_predicate(dialect, key_column, start, end, end_inclusive):
    """Half-open (or inclusive) range on the first key column."""
    key = quote_ident(dialect, key_column)
    end_op = "<=" if end_inclusive else "<"
    return f"{key} >= {sql_literal(start)} AND {key} {end_op} {sql_literal(end)}"


def _where(*conditions):
    """Join conditions with AND, each parenthesized.

    User filters may contain OR; bare concatenation lets SQL precedence
    widen the range predicate (`k >= a AND k < b OR x` admits every x row
    into every sibling segment).
    """
    conds = [f"({c})" for c in conditions if c]
    return ("WHERE " + " AND ".join(conds)) if conds else ""


def build_null_key_count_sql(dialect, table, key_column, filter_sql=None):
    """Count rows whose range key is NULL (invisible to MIN/MAX and ranges)."""
    key = quote_ident(dialect, key_column)
    return f"SELECT COUNT(*) AS cnt FROM {_quote_table(dialect, table)} " + _where(
        f"{key} IS NULL", filter_sql
    )


def build_min_max_sql(dialect, table, key_column, filter_sql=None):
    key = quote_ident(dialect, key_column)
    return (
        f"SELECT MIN({key}) AS kmin, MAX({key}) AS kmax FROM {_quote_table(dialect, table)} "
        + _where(filter_sql)
    )


def build_count_sql(
    dialect, table, key_column, start, end, end_inclusive, filter_sql=None
):
    key = quote_ident(dialect, key_column)
    rng = _range_predicate(dialect, key_column, start, end, end_inclusive)
    return f"SELECT COUNT(*) AS cnt FROM {_quote_table(dialect, table)} " + _where(
        rng, filter_sql
    )


def build_boundary_sample_sql(
    dialect,
    table,
    key_column,
    start,
    end,
    end_inclusive,
    offset,
    filter_sql=None,
):
    """One boundary sample: the key at ordinal position `offset` (0-based).

    The sample is taken from WITHIN the range [start, end] (end inclusive per
    end_inclusive). Sampling without the range predicate at recursion depth >= 1
    applies the subrange's ordinal offsets to the whole table, yielding
    boundaries outside the subrange and overlapping sibling segments
    (double-counted totals).
    """
    key = quote_ident(dialect, key_column)
    rng = _range_predicate(dialect, key_column, start, end, end_inclusive)
    return (
        f"SELECT {key} AS b FROM {_quote_table(dialect, table)} "
        + _where(rng, filter_sql)
        + f" ORDER BY {key} LIMIT 1 OFFSET {int(offset)}"
    )


def build_columnar_boundaries_sql(
    dialect,
    table,
    key_column,
    start,
    end,
    end_inclusive,
    bisection_factor,
    filter_sql=None,
    farm=False,
):
    """Approximate all columnar key-range boundaries from a fixed-rate sample.

    The deterministic hash predicate works for string and numeric keys. The
    window sorts only selected rows, avoiding full-table offsets and full-table
    window sorts under normal hash distributions. Boundaries affect work
    distribution only: applying every emitted boundary to both sides preserves
    ChunkHash equality semantics.
    """
    key = quote_ident(dialect, key_column)
    rng = _range_predicate(dialect, key_column, start, end, end_inclusive)
    sample_hash = _hash_int(dialect, _canonical(dialect, [key_column]), farm)
    sample = f"MOD(ABS({sample_hash}), {consts.CHUNK_HASH_COLUMNAR_SAMPLE_MODULUS}) = 0"
    ranked = (
        f"SELECT {key} AS b, NTILE({int(bisection_factor)}) "
        f"OVER (ORDER BY {key}) AS seg FROM {_quote_table(dialect, table)} "
        + _where(rng, sample, filter_sql)
    )
    return (
        "SELECT MIN(b) AS b FROM ("
        + ranked
        + ") AS chunk_hash_boundaries WHERE seg > 1 GROUP BY seg ORDER BY seg"
    )


def build_keyset_checksum_sql(
    dialect,
    table,
    primary_keys,
    comparison_columns,
    start,
    end,
    end_inclusive,
    num_buckets,
    filter_sql=None,
    farm=False,
):
    """Per-range bucket checksums (keyset strategy).

    The row checksum hashes primary_keys + comparison_columns
    (_row_hash_columns): a key-only change must alter the checksum, not only
    the bucket number. Per-bucket counts ride the same query for the range
    total, so no separate COUNT(*) runs below the root.
    """
    bucket = _bucket_expr(dialect, primary_keys, num_buckets, farm)
    ck = _checksum_sum(
        dialect,
        _canonical(dialect, _row_hash_columns(primary_keys, comparison_columns)),
        farm,
    )
    rng = _range_predicate(dialect, primary_keys[0], start, end, end_inclusive)
    return (
        f"SELECT {bucket} AS bucket, COUNT(*) AS cnt, {ck} AS checksum "
        f"FROM {_quote_table(dialect, table)} "
        + _where(rng, filter_sql)
        + " GROUP BY 1"
    )


def build_group_by_checksum_sql(
    dialect,
    table,
    primary_keys,
    comparison_columns,
    start,
    end,
    end_inclusive,
    boundaries,
    num_buckets,
    filter_sql=None,
    farm=False,
):
    """ONE query returning bucket checksums for all sub-segments at once.

    `boundaries` are interior split points b1..bk; sub-segment i (0-based) is
    [start,b1), [b1,b2), ..., [bk, end] -- matching the driver's subrange
    construction, with the final segment inheriting the parent's end
    inclusivity. Per-segment totals are summed from the returned bucket rows,
    so no separate count queries are issued.
    """
    key = quote_ident(dialect, primary_keys[0])
    cases = " ".join(
        f"WHEN {key} < {sql_literal(b)} THEN {i}" for i, b in enumerate(boundaries)
    )
    seg_case = f"CASE {cases} ELSE {len(boundaries)} END"
    bucket = _bucket_expr(dialect, primary_keys, num_buckets, farm)
    ck = _checksum_sum(
        dialect,
        _canonical(dialect, _row_hash_columns(primary_keys, comparison_columns)),
        farm,
    )
    rng = _range_predicate(dialect, primary_keys[0], start, end, end_inclusive)
    return (
        f"SELECT {seg_case} AS seg, {bucket} AS bucket, COUNT(*) AS cnt, {ck} AS checksum "
        f"FROM {_quote_table(dialect, table)} "
        + _where(rng, filter_sql)
        + " GROUP BY 1, 2"
    )


def build_bucket_download_sql(
    dialect,
    table,
    primary_keys,
    comparison_columns,
    start,
    end,
    end_inclusive,
    num_buckets,
    buckets=None,
    filter_sql=None,
    farm=False,
):
    """Download (keys, row hash) rows, optionally only for `buckets`."""
    key_sel = ", ".join(quote_ident(dialect, k) for k in primary_keys)
    row_hash = _row_hash_expr(
        dialect,
        _canonical(dialect, _row_hash_columns(primary_keys, comparison_columns)),
        farm,
    )
    conds = [_range_predicate(dialect, primary_keys[0], start, end, end_inclusive)]
    if buckets:
        bucket = _bucket_expr(dialect, primary_keys, num_buckets, farm)
        conds.append(f"{bucket} IN ({', '.join(str(int(b)) for b in buckets)})")
    return (
        f"SELECT {key_sel}, {row_hash} AS row_hash "
        f"FROM {_quote_table(dialect, table)} "
        + _where(*conds, filter_sql)
        + f" ORDER BY {key_sel}"
    )


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------


def _norm_checksum(value):
    """Normalize a checksum value to a canonical string for comparison."""
    try:
        return str(Decimal(str(value)))
    except (InvalidOperation, ValueError):
        return str(value)


def _executor(client):
    """Build a Callable[[str], pandas.DataFrame] from an ibis client.

    Contract: the callable MUST return a pandas DataFrame. Phase-3 wiring may
    inject pre-adapted executors via run_chunk_hash_validation's optional
    parameters when a backend's raw_sql needs translation.
    """

    def _exec(sql):
        result = client.raw_sql(sql)
        if isinstance(result, pandas.DataFrame):
            return result
        raise exceptions.ValidationException(
            "ChunkHash executor must return a pandas DataFrame; got "
            f"{type(result).__name__}. Adapt the client's raw_sql."
        )

    return _exec


def _execute_via_sqlalchemy(engine, sql):
    """Run one read-only query against a SQLAlchemy engine, DataFrame out.

    The vendored SQL backends create engines with pool_pre_ping=True. That
    ping (dbapi.autocommit = True -> psycopg2 set_session) fails with
    "set_session cannot be used inside a transaction" on pooled connections
    returned by successive read queries -- observed deterministically (99 of
    100 checkouts) regardless of isolation options. Fresh DBAPI connections
    per call dodge the pool entirely; a ChunkHash run issues ~100 small
    read-only queries, so the per-call connect cost is irrelevant.

    Uses the engine's own connection factory (``pool._creator``) so
    creator-based engines -- e.g. the Cloud SQL Python Connector, whose URL
    carries no credentials -- keep working.
    """
    rows, columns = [], None
    creator = getattr(getattr(engine, "pool", None), "_creator", None)
    if creator is not None:
        raw = creator()
        try:
            cursor = raw.cursor()
            try:
                cursor.execute(sql)
                rows = cursor.fetchall()
                columns = [d[0] for d in (cursor.description or [])]
            finally:
                try:
                    cursor.close()
                except Exception:
                    pass
        finally:
            try:
                raw.close()
            except Exception:
                pass
        return pandas.DataFrame(rows, columns=columns or None)
    # Unexpected engine shape: fall back to the pooled path in AUTOCOMMIT.
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        res = conn.exec_driver_sql(sql)
        rows = list(res.fetchall())
        columns = list(res.keys())
    return pandas.DataFrame(rows, columns=columns)


def client_dataframe_executor(client):
    """Build a DataFrame-returning executor for an ibis/DVT client.

    Handles the backend families DVT uses:
    - results already materialized as a pandas DataFrame,
    - SQLAlchemy cursors (``fetchall``/``keys``) -- Postgres, MySQL, Cloud SQL,
    - Spanner ``StreamedResultSet`` (column metadata appears only after the
      stream starts being consumed),
    - BigQuery ``RowIterator`` (rows convert via ``dict``).
    """

    def _exec(sql):
        engine = getattr(client, "con", None)
        creator = getattr(getattr(engine, "pool", None), "_creator", None)
        if creator is not None or hasattr(engine, "exec_driver_sql"):
            return _execute_via_sqlalchemy(engine, sql)
        res = client.raw_sql(sql)
        if isinstance(res, pandas.DataFrame):
            return res
        if res is None:
            raise exceptions.ValidationException(
                f"ChunkHash: client '{getattr(client, 'name', '?')}' returned "
                f"no result for: {sql[:80]}"
            )
        if hasattr(res, "fetchall"):
            rows = [tuple(row) for row in res.fetchall()]
            columns = None
            if hasattr(res, "keys"):
                try:
                    columns = list(res.keys())
                except Exception:
                    columns = None
            if columns is None and getattr(res, "description", None):
                columns = [column[0] for column in res.description]
            if columns is None and getattr(res, "cursor", None) is not None:
                columns = [column[0] for column in res.cursor.description]
            if columns is None:
                inner = getattr(res, "result", None)
                fields = getattr(inner, "fields", None) or getattr(res, "fields", None)
                if fields:
                    columns = [field.name for field in fields]
            try:
                res.close()
            except Exception:
                pass
            return pandas.DataFrame(rows, columns=columns)
        if hasattr(res, "fields"):
            rows = [tuple(row) for row in res]
            columns = [field.name for field in res.fields]
            return pandas.DataFrame(rows, columns=columns)
        try:
            return pandas.DataFrame([dict(row) for row in res])
        except (TypeError, ValueError):
            return pandas.DataFrame(list(res))

    return _exec


class _RunState(object):
    def __init__(
        self,
        source_exec,
        target_exec,
        source_dialect,
        target_dialect,
        config,
        source_table,
        target_table,
        run_id,
        source_filter_sql,
        target_filter_sql,
        labels=None,
        pool=None,
        source_plan=_BOUNDARY_KEYSET_PLAN,
        target_plan=_BOUNDARY_KEYSET_PLAN,
        diff_file=None,
    ):
        self.source_exec = source_exec
        self.target_exec = target_exec
        self.source_dialect = source_dialect
        self.target_dialect = target_dialect
        self.source_plan = source_plan
        self.target_plan = target_plan
        self.diff_file = diff_file
        self.farm = False
        self._level_stats = {}
        self.config = config
        self.source_table = source_table
        self.target_table = target_table
        self.run_id = run_id
        self.source_filter_sql = source_filter_sql
        self.target_filter_sql = target_filter_sql
        self.labels = labels or []
        self.pool = pool
        self._lock = threading.Lock()
        self.start_time = datetime.datetime.now(datetime.timezone.utc)
        self.rows = []
        self.downloaded_rows = 0
        self.budget_exceeded = False
        self.any_failure = False


def _parse_bucket_map(df, seg_column=None):
    """DataFrame -> {seg: {bucket: (cnt, checksum_str)}} (or no seg level)."""

    def _rows(frame):
        for _, row in frame.iterrows():
            yield int(row["bucket"]), int(row["cnt"]), _norm_checksum(row["checksum"])

    if df is None or df.empty:
        return {}
    if seg_column and seg_column in df.columns:
        maps = {}
        for _, row in df.iterrows():
            maps.setdefault(int(row[seg_column]), {})[int(row["bucket"])] = (
                int(row["cnt"]),
                _norm_checksum(row["checksum"]),
            )
        return maps
    # Flat {bucket: (cnt, checksum)} -- consumers (count sums, comparisons,
    # mismatched-bucket selection) expect NO segment wrapper in this case.
    return {b: (c, k) for b, c, k in _rows(df)}


def _mismatched_buckets(src_map, tgt_map):
    all_buckets = set(src_map) | set(tgt_map)
    return sorted(b for b in all_buckets if src_map.get(b) != tgt_map.get(b))


def _row(
    run_id,
    source_table,
    target_table,
    chunk_start,
    chunk_end,
    source_rows,
    target_rows,
    difference_count,
    differing_keys,
    status,
):
    return {
        "run_id": run_id,
        "source_table_name": source_table,
        "target_table_name": target_table,
        "validation_type": VALIDATION_TYPE_CHUNK_HASH,
        "chunk_start": None if chunk_start is None else str(chunk_start),
        "chunk_end": None if chunk_end is None else str(chunk_end),
        "source_rows": source_rows,
        "target_rows": target_rows,
        "difference_count": difference_count,
        "differing_keys": differing_keys,
        "validation_status": status,
    }


def _classify_downloads(source_df, target_df, primary_keys, emit=False):
    """Outer-join downloaded (keys, row_hash) frames; classify differences.

    With emit=True returns (total, sample, classified) where classified is
    the full per-key class list (no truncation) for streaming to a diff file.
    """
    if source_df is None or source_df.empty:
        source_df = pandas.DataFrame(columns=primary_keys + ["row_hash"])
    if target_df is None or target_df.empty:
        target_df = pandas.DataFrame(columns=primary_keys + ["row_hash"])
    datetime_keys = [
        key
        for key in primary_keys
        if pandas.api.types.is_datetime64_any_dtype(source_df[key])
        or pandas.api.types.is_datetime64_any_dtype(target_df[key])
    ]
    if datetime_keys:
        source_df = source_df.copy()
        target_df = target_df.copy()
        for key in datetime_keys:
            source_df[key] = pandas.to_datetime(source_df[key], utc=True)
            target_df[key] = pandas.to_datetime(target_df[key], utc=True)

    merged = source_df.merge(
        target_df,
        on=primary_keys,
        how="outer",
        suffixes=("_source", "_target"),
        indicator=True,
    )
    only_source = merged[merged["_merge"] == "left_only"]
    only_target = merged[merged["_merge"] == "right_only"]
    both = merged[merged["_merge"] == "both"]
    hash_mismatch = both[
        both["row_hash_source"].astype(str) != both["row_hash_target"].astype(str)
    ]

    def _sorted(records):
        return sorted(records, key=lambda r: tuple(str(r[k]) for k in primary_keys))

    keys_source = _sorted(only_source[primary_keys].to_dict(orient="records"))
    keys_target = _sorted(only_target[primary_keys].to_dict(orient="records"))
    keys_mismatch = _sorted(hash_mismatch[primary_keys].to_dict(orient="records"))
    sample = (keys_source + keys_target + keys_mismatch)[:10]
    total = len(keys_source) + len(keys_target) + len(keys_mismatch)
    if emit:
        classified = (
            [{"class": "only_in_source", "key": r} for r in keys_source]
            + [{"class": "only_in_target", "key": r} for r in keys_target]
            + [{"class": "mismatch", "key": r} for r in keys_mismatch]
        )
        return total, sample, classified
    return total, sample


def _reserve(state, est):
    """Atomically reserve `est` rows of the download budget.

    Returns False (and sets budget_exceeded) if the hard cap would be
    exceeded; otherwise reserves and returns True. Reservation is
    conservative on purpose: the cap is never exceeded, even though a burst
    of large reservations can exhaust the budget slightly early (see ADR-0003
    Phase 4 note).
    """
    with state._lock:
        if (
            state.config.max_diff_rows is not None
            and state.downloaded_rows + est > state.config.max_diff_rows
        ):
            state.budget_exceeded = True
            return False
        state.downloaded_rows += est
        return True


def _reconcile_download(state, reserved, actual):
    """Adjust the reserved download count down to what was actually fetched.

    Rows inserted between the checksum and the download can make actual
    exceed reserved; the counter is corrected and the overflow flagged so
    the summary reports fail rather than silently exceeding the cap.
    """
    with state._lock:
        state.downloaded_rows += actual - reserved
        if (
            state.config.max_diff_rows is not None
            and state.downloaded_rows > state.config.max_diff_rows
        ):
            state.budget_exceeded = True


def _download_and_diff(state, start, end, end_inclusive, src_map, tgt_map, buckets):
    """Bucket-filtered download + local classification.

    `buckets` is the precomputed mismatched-bucket list. Returns
    (total, sample, actual_downloaded).
    """
    cfg = state.config
    src_sql = build_bucket_download_sql(
        state.source_dialect,
        state.source_table,
        cfg.primary_keys,
        cfg.comparison_columns,
        start,
        end,
        end_inclusive,
        cfg.num_buckets,
        buckets=buckets,
        filter_sql=state.source_filter_sql,
        farm=state.farm,
    )
    tgt_sql = build_bucket_download_sql(
        state.target_dialect,
        state.target_table,
        cfg.primary_keys,
        cfg.comparison_columns,
        start,
        end,
        end_inclusive,
        cfg.num_buckets,
        buckets=buckets,
        filter_sql=state.target_filter_sql,
        farm=state.farm,
    )
    source_df = state.source_exec(src_sql)
    target_df = state.target_exec(tgt_sql)
    actual = int(len(source_df) + len(target_df))
    if state.diff_file is not None:
        total, sample, classified = _classify_downloads(
            source_df, target_df, cfg.primary_keys, emit=True
        )
        with state._lock:
            for record in classified:
                state.diff_file.write(json.dumps(record, default=str) + "\n")
    else:
        total, sample = _classify_downloads(source_df, target_df, cfg.primary_keys)
    return total, sample, actual


def _sample_boundaries(
    state,
    start,
    end,
    end_inclusive,
    count,
    sample_exec,
    sample_dialect,
    sample_table,
    strategy,
    filter_sql,
    parallel=False,
):
    """Boundary keys at even ordinals within the range (from one side).

    Columnar sources deterministically sample key hashes, then window only that
    sample. Row stores sample individual offsets, optionally in parallel at the
    top level.
    """
    cfg = state.config
    n = cfg.bisection_factor
    if count <= 0 or n <= 1:
        return []

    if strategy == _STRATEGY_GROUP_BY:
        sql = build_columnar_boundaries_sql(
            sample_dialect,
            sample_table,
            cfg.primary_keys[0],
            start,
            end,
            end_inclusive,
            n,
            filter_sql=filter_sql,
            farm=state.farm,
        )
        df = sample_exec(sql)
        values = [] if df is None or df.empty else df.iloc[:, 0].tolist()
    else:
        offsets = [count * i // n for i in range(1, n) if 0 < count * i // n < count]

        def _sample(offset):
            sql = build_boundary_sample_sql(
                sample_dialect,
                sample_table,
                cfg.primary_keys[0],
                start,
                end,
                end_inclusive,
                offset,
                filter_sql=filter_sql,
            )
            df = sample_exec(sql)
            if df is not None and not df.empty:
                value = df.iloc[0, 0]
                if value is not None and str(value) != str(start):
                    return value
            return None

        if parallel and state.pool is not None:
            values = list(state.pool.map(_sample, offsets))
        else:
            values = [_sample(offset) for offset in offsets]

    # Deduplicate while preserving order (sparse keys may repeat samples).
    seen, unique = set(), []
    for b in values:
        if b is None or str(b) == str(start):
            continue
        key = str(b)
        if key not in seen:
            seen.add(key)
            unique.append(b)
    return unique


def _resolve_subrange(state, sub_start, sub_end, sub_inc, sub_src, sub_tgt, depth):
    """Resolve one subrange (which may recurse). Returns a list of rows."""
    cfg = state.config
    sub_src_count = sum(c for c, _ in sub_src.values())
    sub_tgt_count = sum(c for c, _ in sub_tgt.values())
    if sub_src == sub_tgt:
        return [
            _row(
                state.run_id,
                state.source_table,
                state.target_table,
                sub_start,
                sub_end,
                sub_src_count,
                sub_tgt_count,
                0,
                [],
                consts.VALIDATION_STATUS_SUCCESS,
            )
        ]
    if max(sub_src_count, sub_tgt_count) <= cfg.bisection_threshold:
        return [
            _finish_leaf(
                state,
                sub_start,
                sub_end,
                sub_inc,
                sub_src_count,
                sub_tgt_count,
                sub_src,
                sub_tgt,
            )
        ]
    if depth + 1 <= cfg.max_depth:
        return _process_range(
            state,
            sub_start,
            sub_end,
            sub_inc,
            depth + 1,
            src_count=sub_src_count,
            tgt_count=sub_tgt_count,
        )
    # Depth cap reached: download if the budget allows (the leaf's reserve
    # decides), else a budget_exceeded row.
    return [
        _finish_leaf(
            state,
            sub_start,
            sub_end,
            sub_inc,
            sub_src_count,
            sub_tgt_count,
            sub_src,
            sub_tgt,
        )
    ]


def _progress(state, depth, src_count, tgt_count):
    with state._lock:
        state._level_stats[depth] = state._level_stats.get(depth, 0) + 1
        logging.info(
            "ChunkHash level=%d segments_seen=%d downloaded_rows=%d",
            depth,
            state._level_stats[depth],
            state.downloaded_rows,
        )


def _process_range(
    state, start, end, end_inclusive, depth, src_count=None, tgt_count=None
):
    """Resolve a range into result rows (may recurse). Returns a list of rows.

    With parallel execution enabled (state.pool and depth == 0), the boundary
    sampling, per-side keyset map batches, and subrange resolution are
    dispatched to the pool. Workers never re-enter the pool, so recursion
    stays serial and there is no oversubscription. Results are always joined
    in submission order, so output is deterministic regardless of parallelism.

    src_count/tgt_count carry the parent's per-segment totals from its bucket
    maps; when provided, the per-range COUNT(*) queries are skipped entirely.
    """
    cfg = state.config
    key_col = cfg.primary_keys[0]
    parallel = state.pool is not None and depth == 0

    if src_count is None:
        src_count_sql = build_count_sql(
            state.source_dialect,
            state.source_table,
            key_col,
            start,
            end,
            end_inclusive,
            state.source_filter_sql,
        )
        src_count = int(state.source_exec(src_count_sql).iloc[0, 0])
    if tgt_count is None:
        tgt_count_sql = build_count_sql(
            state.target_dialect,
            state.target_table,
            key_col,
            start,
            end,
            end_inclusive,
            state.target_filter_sql,
        )
        tgt_count = int(state.target_exec(tgt_count_sql).iloc[0, 0])

    if src_count == 0 and tgt_count == 0:
        return [
            _row(
                state.run_id,
                state.source_table,
                state.target_table,
                start,
                end,
                0,
                0,
                0,
                [],
                consts.VALIDATION_STATUS_SUCCESS,
            )
        ]

    # A grouped-boundary side deterministically samples key hashes, then
    # windows only that bounded sample. Keyset-boundary sides use offset
    # sampling, so sample from whichever side has the cheaper strategy.
    if state.source_plan.range_expansion == _STRATEGY_GROUP_BY:
        sample_side_source = True
    elif state.target_plan.range_expansion == _STRATEGY_GROUP_BY:
        sample_side_source = False
    else:
        sample_side_source = src_count >= tgt_count
    sample_exec = state.source_exec if sample_side_source else state.target_exec
    sample_dialect = (
        state.source_dialect if sample_side_source else state.target_dialect
    )
    sample_table = state.source_table if sample_side_source else state.target_table
    sample_plan = state.source_plan if sample_side_source else state.target_plan
    sample_filter_sql = (
        state.source_filter_sql if sample_side_source else state.target_filter_sql
    )
    _progress(state, depth, src_count, tgt_count)
    boundaries = _sample_boundaries(
        state,
        start,
        end,
        end_inclusive,
        max(src_count, tgt_count),
        sample_exec,
        sample_dialect,
        sample_table,
        sample_plan.range_expansion,
        sample_filter_sql,
        parallel=parallel,
    )
    if not boundaries:
        # Range cannot be split further (all samples collapse): diff directly,
        # guarded by the budget.
        src_sql = build_keyset_checksum_sql(
            state.source_dialect,
            state.source_table,
            cfg.primary_keys,
            cfg.comparison_columns,
            start,
            end,
            end_inclusive,
            cfg.num_buckets,
            state.source_filter_sql,
            farm=state.farm,
        )
        tgt_sql = build_keyset_checksum_sql(
            state.target_dialect,
            state.target_table,
            cfg.primary_keys,
            cfg.comparison_columns,
            start,
            end,
            end_inclusive,
            cfg.num_buckets,
            state.target_filter_sql,
            farm=state.farm,
        )
        src_map = _parse_bucket_map(state.source_exec(src_sql))
        tgt_map = _parse_bucket_map(state.target_exec(tgt_sql))
        return [
            _finish_leaf(
                state, start, end, end_inclusive, src_count, tgt_count, src_map, tgt_map
            )
        ]

    # Subranges: [start,b1), [b1,b2), ..., [bk, end]; the final one inherits
    # the parent's end inclusivity.
    edges = [start] + boundaries
    subranges = [(edges[i], edges[i + 1], False) for i in range(len(edges) - 1)]
    subranges.append((boundaries[-1], end, end_inclusive))

    # Unified grouped expansion (ADR-0003 amendment 2026-09-13): ONE query
    # for all sub-segments on every engine. Bisection always checksums all
    # children of a mismatching range, so the whole parent range is read
    # either way; grouping eliminates k-1 round-trips per level and lets
    # distributed engines parallelize one wide scan server-side.
    def _maps_for(dialect, table, exec_, filter_sql):
        sql = build_group_by_checksum_sql(
            dialect,
            table,
            cfg.primary_keys,
            cfg.comparison_columns,
            start,
            end,
            end_inclusive,
            boundaries,
            cfg.num_buckets,
            filter_sql,
            farm=state.farm,
        )
        seg_maps = _parse_bucket_map(exec_(sql), seg_column="seg")
        return [seg_maps.get(i, {}) for i in range(len(subranges))]

    src_maps = _maps_for(
        state.source_dialect,
        state.source_table,
        state.source_exec,
        state.source_filter_sql,
    )
    tgt_maps = _maps_for(
        state.target_dialect,
        state.target_table,
        state.target_exec,
        state.target_filter_sql,
    )

    if parallel and state.pool is not None:
        futures = [
            state.pool.submit(
                _resolve_subrange,
                state,
                sub_start,
                sub_end,
                sub_inc,
                sub_src,
                sub_tgt,
                depth,
            )
            for (sub_start, sub_end, sub_inc), sub_src, sub_tgt in zip(
                subranges, src_maps, tgt_maps
            )
        ]
        rows = []
        for future in futures:
            rows.extend(future.result())
        return rows

    rows = []
    for (sub_start, sub_end, sub_inc), sub_src, sub_tgt in zip(
        subranges, src_maps, tgt_maps
    ):
        rows.extend(
            _resolve_subrange(
                state, sub_start, sub_end, sub_inc, sub_src, sub_tgt, depth
            )
        )
    return rows


def _finish_leaf(
    state, start, end, end_inclusive, src_count, tgt_count, src_map, tgt_map
):
    """Download mismatched buckets, classify, and return one result row.

    Equal maps short-circuit to a success row without any download (the
    subrange loop also checks equality before calling; this covers the
    'no boundaries -> leaf' path where repeated boundary samples collapse
    and every segment would otherwise download in full).
    """
    if src_map == tgt_map:
        return _row(
            state.run_id,
            state.source_table,
            state.target_table,
            start,
            end,
            src_count,
            tgt_count,
            0,
            [],
            consts.VALIDATION_STATUS_SUCCESS,
        )
    buckets = _mismatched_buckets(src_map, tgt_map)
    est = sum(c for b, (c, _) in src_map.items() if b in buckets) + sum(
        c for b, (c, _) in tgt_map.items() if b in buckets
    )
    if not _reserve(state, est):
        if state.diff_file is not None:
            # Terminal marker: downstream must never read a partial diff
            # as complete.
            with state._lock:
                state.diff_file.write(json.dumps({"class": "budget_exceeded"}) + "\n")
        return _row(
            state.run_id,
            state.source_table,
            state.target_table,
            start,
            end,
            src_count,
            tgt_count,
            -1,
            [],
            "budget_exceeded",  # normalized to fail in _assemble_result_dataframe
        )
    total, sample, actual = _download_and_diff(
        state, start, end, end_inclusive, src_map, tgt_map, buckets
    )
    _reconcile_download(state, est, actual)
    status = (
        consts.VALIDATION_STATUS_FAIL if total > 0 else consts.VALIDATION_STATUS_SUCCESS
    )
    if total > 0:
        state.any_failure = True
    return _row(
        state.run_id,
        state.source_table,
        state.target_table,
        start,
        end,
        src_count,
        tgt_count,
        total,
        sample,
        status,
    )


def _assemble_result_dataframe(state):
    """Emit DVT's standard result schema (mirrors SchemaValidation's layout).

    ChunkHash-specific detail (chunk ranges, differing keys) rides along as
    extra trailing columns; the standard block keeps every existing result
    handler and results table working unmodified.
    """
    rows = state.rows
    n = len(rows)
    end_time = datetime.datetime.now(datetime.timezone.utc)
    df = pandas.DataFrame(
        {
            consts.SOURCE_COLUMN_NAME: ["hash_sum"] * n,
            consts.TARGET_COLUMN_NAME: ["hash_sum"] * n,
            consts.SOURCE_AGG_VALUE: [r["source_rows"] for r in rows],
            consts.TARGET_AGG_VALUE: [r["target_rows"] for r in rows],
            consts.VALIDATION_STATUS: [r["validation_status"] for r in rows],
        }
    )
    df.insert(loc=0, column=consts.CONFIG_RUN_ID, value=state.run_id)
    df.insert(loc=1, column=consts.VALIDATION_NAME, value="ChunkHash")
    df.insert(loc=2, column=consts.VALIDATION_TYPE, value="ChunkHash")
    df.insert(loc=3, column=consts.CONFIG_LABELS, value=[state.labels] * n)
    df.insert(loc=4, column=consts.CONFIG_START_TIME, value=state.start_time)
    df.insert(loc=5, column=consts.CONFIG_END_TIME, value=end_time)
    df.insert(loc=6, column=consts.SOURCE_TABLE_NAME, value=state.source_table)
    df.insert(loc=7, column=consts.TARGET_TABLE_NAME, value=state.target_table)
    df.insert(loc=10, column=consts.AGGREGATION_TYPE, value="ChunkHash")
    df.insert(
        loc=14,
        column=consts.CONFIG_PRIMARY_KEYS,
        value=[json.dumps(state.config.primary_keys)] * n,
    )
    df.insert(loc=15, column=consts.NUM_RANDOM_ROWS, value=None)
    df.insert(loc=16, column=consts.GROUP_BY_COLUMNS, value=None)
    df.insert(
        loc=17,
        column=consts.VALIDATION_DIFFERENCE,
        value=[r["difference_count"] for r in rows],
    )
    df.insert(loc=18, column=consts.VALIDATION_PCT_THRESHOLD, value=None)
    # budget_exceeded rows carry real findings; map to DVT's standard fail
    # status so --filter-status and result handlers see them.
    status_out = [
        (
            consts.VALIDATION_STATUS_FAIL
            if r["validation_status"] == "budget_exceeded"
            else r["validation_status"]
        )
        for r in rows
    ]
    df[consts.VALIDATION_STATUS] = status_out
    df["chunk_start"] = [r["chunk_start"] for r in rows]
    df["chunk_end"] = [r["chunk_end"] for r in rows]
    df["differing_keys"] = [r["differing_keys"] for r in rows]
    return df


def run_chunk_hash_validation(
    source_client,
    target_client,
    config,
    run_id,
    source_table,
    target_table,
    source_filter_sql=None,
    target_filter_sql=None,
    source_executor=None,
    target_executor=None,
    labels=None,
    diff_file=None,
):
    """Run a ChunkHash validation; returns the result as a pandas DataFrame.

    Executors default to the clients' raw_sql and MUST return pandas
    DataFrames (inject adapted callables via source_executor/target_executor
    when a backend needs translation). The result uses DVT's standard result
    schema so existing result handlers work unmodified.
    """
    preflight(source_client, target_client, config)
    source_exec = source_executor or _executor(source_client)
    target_exec = target_executor or _executor(target_client)
    pool = None
    if config.max_parallelism > 1:
        pool = ThreadPoolExecutor(max_workers=config.max_parallelism)
    source_plan = _execution_plan_for_client(source_client)
    target_plan = _execution_plan_for_client(target_client)
    state = _RunState(
        source_exec,
        target_exec,
        getattr(source_client, "name", ""),
        getattr(target_client, "name", ""),
        config,
        source_table,
        target_table,
        run_id,
        source_filter_sql,
        target_filter_sql,
        labels=labels,
        pool=pool,
        source_plan=source_plan,
        target_plan=target_plan,
        diff_file=diff_file,
    )
    # FARM_FINGERPRINT only when BOTH sides are Google dialects; digests are
    # engine-native and comparable only Google-to-Google.
    state.farm = (
        state.source_dialect in _GOOGLE_PAIR_BACKENDS
        and state.target_dialect in _GOOGLE_PAIR_BACKENDS
    )

    key_col = config.primary_keys[0]
    # NULL range keys are invisible to MIN/MAX and to every range predicate;
    # rows with a NULL first key would be silently skipped, so reject them.
    for role, exec_, dialect, table, filter_sql in (
        (
            "source",
            state.source_exec,
            state.source_dialect,
            source_table,
            source_filter_sql,
        ),
        (
            "target",
            state.target_exec,
            state.target_dialect,
            target_table,
            target_filter_sql,
        ),
    ):
        null_key_sql = build_null_key_count_sql(dialect, table, key_col, filter_sql)
        null_keys = int(exec_(null_key_sql).iloc[0, 0])
        if null_keys:
            raise exceptions.ValidationException(
                f"ChunkHash found {null_keys} rows on the {role} table where "
                f"primary key '{key_col}' is NULL. NULL key rows cannot be "
                "range-partitioned; clean them or choose a non-nullable key."
            )

    src_mm = state.source_exec(
        build_min_max_sql(
            state.source_dialect, source_table, key_col, source_filter_sql
        )
    )
    tgt_mm = state.target_exec(
        build_min_max_sql(
            state.target_dialect, target_table, key_col, target_filter_sql
        )
    )
    src_min, src_max = (
        (src_mm.iloc[0, 0], src_mm.iloc[0, 1]) if not src_mm.empty else (None, None)
    )
    tgt_min, tgt_max = (
        (tgt_mm.iloc[0, 0], tgt_mm.iloc[0, 1]) if not tgt_mm.empty else (None, None)
    )

    def _missing(v):
        # Backends may surface empty aggregates as NaN rather than None.
        return v is None or (not isinstance(v, str) and pandas.isna(v))

    src_min = None if _missing(src_min) else src_min
    tgt_min = None if _missing(tgt_min) else tgt_min
    src_max = None if _missing(src_max) else src_max
    tgt_max = None if _missing(tgt_max) else tgt_max

    if src_min is None and tgt_min is None:
        state.rows.append(
            _row(
                run_id,
                source_table,
                target_table,
                None,
                None,
                0,
                0,
                0,
                [],
                consts.VALIDATION_STATUS_SUCCESS,
            )
        )
    else:
        # Union of both sides' key ranges (reladiff's disjoint-range second
        # pass, adapted): bisection localizes rows one side doesn't share --
        # the other side counts 0 and the mismatch surfaces immediately --
        # so validating the union never silently skips target-only rows
        # outside the source's [min,max].
        lo = min(v for v in (src_min, tgt_min) if v is not None)
        hi = max(v for v in (src_max, tgt_max) if v is not None)
        if pool is not None:
            # DVT's own executor pattern (data_validation.py _execute_validation):
            # a with block that shuts the pool down (wait=True) on exit.
            with pool:
                state.rows.extend(_process_range(state, lo, hi, True, 0))
        else:
            state.rows.extend(_process_range(state, lo, hi, True, 0))

    # Summary row: aggregates of the terminal chunk rows.
    src_total = sum(r["source_rows"] for r in state.rows if r["source_rows"] >= 0)
    tgt_total = sum(r["target_rows"] for r in state.rows if r["target_rows"] >= 0)
    diff_total = sum(
        r["difference_count"] for r in state.rows if r["difference_count"] >= 0
    )
    status = (
        consts.VALIDATION_STATUS_FAIL
        if state.budget_exceeded
        else (
            consts.VALIDATION_STATUS_FAIL
            if state.any_failure or diff_total > 0
            else consts.VALIDATION_STATUS_SUCCESS
        )
    )
    state.rows.append(
        _row(
            run_id,
            source_table,
            target_table,
            None,
            None,
            src_total,
            tgt_total,
            diff_total,
            [],
            status,
        )
    )

    logging.info(
        "ChunkHash validation finished: status=%s chunks=%d downloaded_rows=%d",
        status,
        max(len(state.rows) - 1, 0),
        state.downloaded_rows,
    )
    return _assemble_result_dataframe(state)
