import sqlite3

import pytest

from dbenv.db import run_sql
from dbenv.scoring import has_order_by, score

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


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT name FROM singer ORDER BY age",
        "select name from singer order by age desc",
        "SELECT name FROM singer ORDER   BY age",
        "SELECT name FROM singer ORDER\nBY age",
    ],
)
def test_has_order_by_true(sql):
    assert has_order_by(sql) is True


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT name FROM singer",
        "SELECT order_by_me FROM orders",
        "SELECT name FROM singer GROUP BY name",
    ],
)
def test_has_order_by_false(sql):
    assert has_order_by(sql) is False


def test_same_sql_scores_true(db_path):
    assert score(db_path, "SELECT name FROM singer", "SELECT name FROM singer") is True


def test_different_sql_with_same_result_scores_true(db_path):
    assert score(db_path, "SELECT count(singer_id) FROM singer", "SELECT count(*) FROM singer") is True


def test_wrong_result_scores_false(db_path):
    assert score(db_path, "SELECT count(age) FROM singer", "SELECT count(*) FROM singer") is False


def test_extra_column_scores_false(db_path):
    assert score(db_path, "SELECT name, age FROM singer", "SELECT name FROM singer") is False


def test_row_order_is_ignored_when_gold_has_no_order_by(db_path):
    pred = "SELECT name FROM singer ORDER BY singer_id DESC"
    gold = "SELECT name FROM singer"
    assert score(db_path, pred, gold) is True


def test_row_order_matters_when_gold_has_order_by(db_path):
    gold = "SELECT name FROM singer ORDER BY singer_id"
    assert score(db_path, "SELECT name FROM singer ORDER BY singer_id", gold) is True
    assert score(db_path, "SELECT name FROM singer ORDER BY singer_id DESC", gold) is False


def test_pred_with_sql_error_scores_false(db_path):
    assert score(db_path, "SELECT nope FROM singer", "SELECT name FROM singer") is False


def test_pred_that_is_not_a_select_scores_false_and_changes_nothing(db_path):
    assert score(db_path, "DELETE FROM singer", "SELECT name FROM singer") is False
    assert run_sql(db_path, "SELECT count(*) FROM singer") == [(3,)]


def test_pred_that_times_out_scores_false(db_path):
    assert score(db_path, ENDLESS_SQL, "SELECT name FROM singer", timeout_s=0.2) is False


def test_broken_gold_sql_is_an_error_not_a_zero(db_path):
    with pytest.raises(sqlite3.Error):
        score(db_path, "SELECT name FROM singer", "SELECT nope FROM singer")
