import sqlite3

import pytest

from dbenv.db import run_sql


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


def test_returns_rows_as_list_of_tuples(db_path):
    rows = run_sql(db_path, "SELECT name, age FROM singer ORDER BY singer_id")
    assert rows == [("Joe", 52), ("Tim", 29), ("Ann", None)]


def test_empty_result_is_empty_list(db_path):
    assert run_sql(db_path, "SELECT name FROM singer WHERE age > 100") == []


def test_bad_sql_raises_sqlite_error(db_path):
    with pytest.raises(sqlite3.Error):
        run_sql(db_path, "SELECT nope FROM singer")


def test_missing_file_raises_and_creates_nothing(tmp_path):
    missing = tmp_path / "missing.sqlite"
    with pytest.raises(FileNotFoundError):
        run_sql(missing, "SELECT 1")
    assert not missing.exists()
