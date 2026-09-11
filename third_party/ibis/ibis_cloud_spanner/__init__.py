# Copyright 2023 Google Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import re
from typing import Any, Mapping, Optional, Tuple

from google.api_core import client_options
import ibis.expr.schema as sch
import ibis.expr.types as ir
from google.cloud import spanner
from ibis.backends.base.sql import BaseSQLBackend

from third_party.ibis.ibis_cloud_spanner.datatypes import (
    dtype_from_spanner_field,
    schema_from_spanner,
)
from third_party.ibis.ibis_cloud_spanner.compiler import SpannerCompiler
from third_party.ibis.ibis_cloud_spanner.client import SpannerCursor
from third_party.ibis.ibis_cloud_spanner.to_pandas import pandas_df

# Aggregate functions DVT uses for column validation. When the compiled SQL
# contains one of these (or a GROUP BY) it is not root-partitionable in Spanner
# and must use the default snapshot path; the Data Boost partitioned path only
# applies to row-validation scans.
_AGGREGATE_SQL_RE = re.compile(
    r"\b(count|sum|avg|min|max|bit_xor|stddev|var_samp|var_pop|"
    r"approx_count_distinct)\s*\(",
    re.IGNORECASE,
)


def _is_aggregate_sql(sql):
    """Return True if compiled SQL is a column-validation aggregate.

    Used to pre-select the execution route: aggregates always use the default
    snapshot path; only non-aggregate (row-scan) SQL is eligible for the
    Data Boost partitioned path when ``use_databoost`` is enabled.
    """
    s = sql.lower()
    return "group by" in s or bool(_AGGREGATE_SQL_RE.search(s))


class Backend(BaseSQLBackend):
    name = "spanner"
    compiler = SpannerCompiler

    def do_connect(
        self,
        instance_id: str,
        database_id: str = None,
        project_id: str = None,
        credentials=None,
        api_endpoint: str = None,
        use_databoost: bool = False,
    ) -> None:

        options = None
        if api_endpoint:
            options = client_options.ClientOptions(api_endpoint=api_endpoint)

        self.client = spanner.Client(
            project=project_id, credentials=credentials, client_options=options
        )
        self.instance = self.client.instance(instance_id)
        self.database_name = self.instance.database(database_id)
        (
            self.data_instance,
            self.dataset,
        ) = parse_instance_and_dataset(instance_id, database_id)
        # When True, execute()/_execute() route eligible SQL through Spanner
        # Data Boost via the partitioned-query path (to_pandas_databoost).
        # Requires partitionable queries + spanner.databases.useDataBoost IAM.
        # Coerce string forms ("false","0","no"...) from CLI/YAML to real bool.
        if isinstance(use_databoost, str):
            use_databoost = use_databoost.strip().lower() in ("true", "1", "yes", "on")
        self.use_databoost = bool(use_databoost)

    def _parse_instance_and_dataset(self, dataset):
        if not dataset and not self.dataset:
            raise ValueError("Unable to determine Cloud Spanner dataset.")
        instance, dataset = parse_instance_and_dataset(
            self.data_instance, (dataset or self.dataset)
        )
        return instance, dataset

    @property
    def instance_id(self):
        return self.data_instance

    @property
    def version(self):
        return spanner.__version__

    @property
    def dataset_id(self):
        return self.dataset

    def table(self, name, database=None):
        t = super().table(name, database=database)
        return t

    def _get_schema_using_query(self, query):
        db = self.instance.database(self.dataset_id)

        with db.snapshot() as snapshot:
            result = snapshot.execute_sql(query)

            # Materialize data for one row so result.fields gets populated
            data = []
            for row in result:
                data.append(row)
                break

            fields = {
                col.name: dtype_from_spanner_field(col.type_) for col in result.fields
            }
        return sch.Schema(fields)

    def _get_table_schema(self, qualified_name):
        table = qualified_name
        database = self.database_name
        assert database is not None, "database is None"
        return self.get_schema(table, database=dataset)

    @property
    def current_database(self) -> str:
        return self.database_name

    def list_databases(self, like=None):
        databases = self.instance.list_databases()
        list_db = []
        for row in databases:
            list_db.append((row.name).rsplit("/", 1)[1])
        return list_db

    def list_tables(self, like=None, database=None):
        if database is None:
            db_value = self.dataset_id
        else:
            db_value = database
        db = self.instance.database(db_value)
        tables = [tbl.table_id for tbl in db.list_tables()]

        if like:
            tables = [
                table_name
                for table_name in tables
                if re.match(like, table_name) is not None
            ]
        return tables

    def dvt_list_tables(self, like=None, database=None):
        return self.list_tables(like=like, database=database)

    def exists_table(self, name, database=None):

        if database is None:
            database = self.dataset_id

        db_value = self.instance.database(database)
        result = db_value.table(name).exists()
        return result

    def get_schema(self, table_id, database=None):
        if database is None:
            database = self.dataset_id
        db_value = self.instance.database(database)
        spanner_table = db_value.table(table_id)
        return schema_from_spanner(spanner_table.schema)

    def execute(
        self,
        expr: ir.Expr,
        params: Mapping[ir.Scalar, Any] = None,
        limit: str = "default",
        **kwargs: Any,
    ):
        # Overwrite the execute() method to use Spanner to_pandas
        kwargs.pop("timecontext", None)
        query_ast = self.compiler.to_ast_ensure_limit(expr, limit, params=params)
        sql = query_ast.compile()
        self._log(sql)

        self._register_in_memory_tables(expr)
        db = self.instance.database(self.dataset_id)

        # Pre-select the route: Data Boost (partitioned path) only for
        # non-aggregate SQL (row validation). Aggregations (column validation)
        # always use the default snapshot path - they are not root-partitionable.
        if getattr(self, "use_databoost", False) and not _is_aggregate_sql(sql):
            result = pandas_df.to_pandas_databoost(db, sql, query_parameters=None)
        else:
            with db.snapshot() as snapshot:
                result = pandas_df.to_pandas(snapshot, sql, query_parameters=None)

        return result

    def _execute(self, stmt, results=True, query_parameters=None):
        db = self.instance.database(self.dataset_id)

        # Same route pre-selection as execute(): partitioned path only for
        # non-aggregate SQL when use_databoost is enabled.
        if getattr(self, "use_databoost", False) and not _is_aggregate_sql(stmt):
            data_qry = pandas_df.to_pandas_databoost(db, stmt, query_parameters)
        else:
            with db.snapshot() as snapshot:
                data_qry = pandas_df.to_pandas(snapshot, stmt, query_parameters)
        return data_qry

    def raw_sql(self, query: str, results=False, params=None):
        # Resolve from the CURRENT dataset (set_database may have changed it);
        # the cached handle would keep querying the originally connected db.
        db = self.instance.database(self.dataset_id)
        with db.snapshot() as snapshot:
            # StreamedResultSet is valid only for this snapshot. Materialize
            # before releasing it so repeated ChunkHash queries do not retain
            # Spanner sessions and sockets.
            result = snapshot.execute_sql(query)
            rows = list(result)
            description = [(field.name,) for field in result.fields]
        return SpannerCursor(rows, description)

    def database(self, name=None):
        if name is None and self.dataset is None:
            raise ValueError(
                "Unable to determine Cloud Spanner dataset. Call "
                "client.database('my_dataset') or set_database('my_dataset') "
                "to assign your client a dataset."
            )
        return self.database_class(name or self.dataset, self)

    def set_database(self, name):
        self.data_instance, self.dataset = self._parse_instance_and_dataset(name)

    def dataset(self, database):
        spanner_client = spanner.Client()
        instance = spanner_client.instance(self.data_instance)
        database = instance.database(database)

    def exists_database(self, name):
        return self.instance.database(name).exists()

    def create_table():
        pass

    def create_view():
        pass

    def drop_table():
        pass

    def drop_view():
        pass

    def fetch_from_cursor():
        pass

    def list_primary_key_columns(self, database: str, table: str) -> list:
        """Return a list of primary key column names."""
        # TODO: Related to issue-1253, it's not clear if this is possible, we should revisit if it becomes a requirement.
        return None

    def dvt_tuple_in_supported(self) -> bool:
        """Return True if backend client supports native SQL tuple/struct IN expressions."""
        return True


def parse_instance_and_dataset(
    instance: str, dataset: Optional[str] = None
) -> Tuple[str, str, Optional[str]]:

    data_instance = instance
    dataset = dataset

    return data_instance, dataset
