"""Unit tests for the vendored Spanner raw-SQL client."""

from third_party.ibis.ibis_cloud_spanner import Backend


class _Field(object):
    def __init__(self, name):
        self.name = name


class _Rows(object):
    def __init__(self, snapshot):
        self._snapshot = snapshot
        self.fields = [_Field("value")]

    def __iter__(self):
        if self._snapshot.closed:
            raise RuntimeError("result consumed after its snapshot closed")
        return iter([(1,)])


class _Snapshot(object):
    def __init__(self):
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.closed = True

    def execute_sql(self, query):
        assert query == "SELECT 1"
        return _Rows(self)


class _Database(object):
    def __init__(self, snapshot):
        self._snapshot = snapshot

    def snapshot(self):
        return self._snapshot


class _Instance(object):
    def __init__(self, database):
        self._database = database

    def database(self, name):
        assert name == "db"
        return self._database


def test_raw_sql_materializes_rows_before_releasing_snapshot():
    snapshot = _Snapshot()
    backend = Backend.__new__(Backend)
    backend.instance = _Instance(_Database(snapshot))
    backend.dataset = "db"
    backend.database_name = _Database(snapshot)
    cursor = backend.raw_sql("SELECT 1")

    assert snapshot.closed
    assert cursor.fetchall() == [(1,)]
    assert cursor.description == [("value",)]
