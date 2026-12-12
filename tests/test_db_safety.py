import sqlite3

import pytest

from dbenv.db import check_select, connect_readonly, run_sql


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


# ---------- check_select: only one SELECT statement is allowed ----------

def test_plain_select_is_allowed():
    assert check_select("SELECT name FROM singer") == "SELECT name FROM singer"


def test_spaces_and_trailing_semicolon_are_removed():
    assert check_select("  select 1 ;  ") == "select 1"


def test_with_query_is_allowed():
    sql = "WITH t AS (SELECT name FROM singer) SELECT count(*) FROM t"
    assert check_select(sql) == sql


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE singer",
        "DELETE FROM singer",
        "INSERT INTO singer VALUES (9, 'X', 1)",
        "UPDATE singer SET age = 1",
        "PRAGMA table_info(singer)",
        "",
        "   ",
    ],
)
def test_non_select_is_rejected(sql):
    with pytest.raises(ValueError):
        check_select(sql)


def test_two_statements_are_rejected():
    with pytest.raises(ValueError):
        check_select("SELECT 1; DROP TABLE singer")


# ---------- connect_readonly: the connection itself refuses writes ----------

def test_readonly_connection_can_read(db_path):
    conn = connect_readonly(db_path)
    try:
        assert conn.execute("SELECT count(*) FROM singer").fetchall() == [(3,)]
    finally:
        conn.close()


def test_readonly_connection_refuses_writes(db_path):
    conn = connect_readonly(db_path)
    try:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM singer")
    finally:
        conn.close()


def test_readonly_connection_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        connect_readonly(tmp_path / "missing.sqlite")


# ---------- run_sql: both layers together ----------

def test_run_sql_rejects_writes_and_data_is_untouched(db_path):
    for sql in ["DROP TABLE singer", "DELETE FROM singer", "SELECT 1; DELETE FROM singer"]:
        with pytest.raises(ValueError):
            run_sql(db_path, sql)
    assert run_sql(db_path, "SELECT count(*) FROM singer") == [(3,)]


def test_run_sql_accepts_trailing_semicolon(db_path):
    assert run_sql(db_path, "SELECT count(*) FROM singer;") == [(3,)]
