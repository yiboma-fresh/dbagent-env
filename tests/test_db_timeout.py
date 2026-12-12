import inspect
import sqlite3
import time

import pytest

from dbenv.db import run_sql

# This query never finishes on its own: it keeps counting 1, 2, 3, ...
ENDLESS_SQL = (
    "WITH RECURSIVE counter(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM counter) "
    "SELECT count(*) FROM counter"
)


@pytest.fixture
def db_path(tmp_path):
    """Build a tiny throwaway database for each test."""
    path = tmp_path / "toy.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE singer (singer_id INTEGER PRIMARY KEY, name TEXT, age INTEGER);
        INSERT INTO singer VALUES (1, 'Joe', 52), (2, 'Tim', 29), (3, 'Ann', NULL);
        """
    )
    conn.commit()
    conn.close()
    return path


def test_endless_query_is_stopped(db_path):
    start = time.monotonic()
    with pytest.raises(TimeoutError):
        run_sql(db_path, ENDLESS_SQL, timeout_s=0.3)
    assert time.monotonic() - start < 3


def test_fast_query_is_not_affected(db_path):
    assert run_sql(db_path, "SELECT count(*) FROM singer", timeout_s=0.3) == [(3,)]


def test_default_timeout_is_five_seconds():
    assert inspect.signature(run_sql).parameters["timeout_s"].default == 5.0


def test_bad_sql_is_still_a_sqlite_error_not_a_timeout(db_path):
    with pytest.raises(sqlite3.OperationalError):
        run_sql(db_path, "SELECT nope FROM singer", timeout_s=0.3)


def test_database_still_usable_after_a_timeout(db_path):
    with pytest.raises(TimeoutError):
        run_sql(db_path, ENDLESS_SQL, timeout_s=0.2)
    assert run_sql(db_path, "SELECT name FROM singer WHERE singer_id = 1") == [("Joe",)]


def test_with_delete_gets_past_check_select_but_not_the_readonly_connection(db_path):
    # check_select only looks at the first word, so this one slips through ...
    with pytest.raises(sqlite3.OperationalError):
        run_sql(db_path, "WITH t AS (SELECT 1) DELETE FROM singer")
    # ... but the read-only connection stops it, and the data is untouched
    assert run_sql(db_path, "SELECT count(*) FROM singer") == [(3,)]
