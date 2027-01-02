import sqlite3

import pytest

from dbenv.scoring import same_result_any_columns, score
from dbenv.tasks import Task
from eval.records import paired_p_value, success_interval
from eval.rescore import final_sql, rescore


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "toy.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE singer (singer_id INTEGER PRIMARY KEY, name TEXT, age INTEGER);
        INSERT INTO singer VALUES (1, 'Joe', 52), (2, 'Tim', 29), (3, 'Ann', 41);
        """
    )
    conn.commit()
    conn.close()
    return path


# ---------- same_result_any_columns ----------


def test_equal_results_are_still_equal():
    assert same_result_any_columns([("Joe", 52)], [("Joe", 52)]) is True
    assert same_result_any_columns([], []) is True


def test_swapped_columns_are_accepted():
    rows_a = [("Joe", 52), ("Tim", 29)]
    rows_b = [(29, "Tim"), (52, "Joe")]
    assert same_result_any_columns(rows_a, rows_b) is True


def test_all_rows_must_be_swapped_in_the_same_way():
    assert same_result_any_columns([(1, 2), (3, 4)], [(2, 1), (3, 4)]) is False


def test_an_extra_column_is_still_wrong():
    assert same_result_any_columns([("Joe", 52, 1)], [("Joe", 52)]) is False
    assert same_result_any_columns([("Joe",)], [("Joe", 52)]) is False


def test_a_different_number_of_rows_is_still_wrong():
    assert same_result_any_columns([], [("Joe", 52)]) is False
    assert same_result_any_columns([("Joe", 52)], []) is False
    assert same_result_any_columns([(52, "Joe"), (52, "Joe")], [("Joe", 52)]) is False


def test_row_order_still_counts_when_it_should():
    rows_a = [("Joe", 52), ("Tim", 29)]
    rows_b = [(29, "Tim"), (52, "Joe")]
    assert same_result_any_columns(rows_a, rows_b, ordered=True) is False
    assert same_result_any_columns(rows_a, rows_b[::-1], ordered=True) is True


def test_very_wide_results_are_not_searched():
    row = tuple(range(7))
    assert same_result_any_columns([row], [row]) is True
    assert same_result_any_columns([row], [row[::-1]]) is False


# ---------- score ----------


def test_score_stays_strict_unless_asked(db_path):
    pred, gold = "SELECT name, age FROM singer", "SELECT age, name FROM singer"
    assert score(db_path, pred, gold) is False
    assert score(db_path, pred, gold, any_columns=True) is True
    assert score(db_path, "SELECT name FROM nope", gold, any_columns=True) is False


# ---------- final_sql and rescore ----------


def record(task_id, action, sql, reward):
    return {"task_id": task_id, "reward": reward, "history": [{"action": action, "arguments": {"sql": sql}, "observation": ""}]}


def test_final_sql_is_only_there_when_the_model_answered():
    assert final_sql(record("dev-0", "answer", "SELECT 1", 1.0)) == "SELECT 1"
    assert final_sql(record("dev-0", "query", "SELECT 1", 0.0)) is None
    assert final_sql({"task_id": "dev-0", "reward": 0.0, "history": []}) is None


def test_rescore_counts_both_ways_and_names_the_gained_tasks(db_path):
    gold = "SELECT age, name FROM singer"
    tasks = {f"dev-{i}": Task(f"dev-{i}", "toy", "q", gold, db_path) for i in range(4)}
    records = [
        record("dev-0", "answer", "SELECT age, name FROM singer", 1.0),
        record("dev-1", "answer", "SELECT name, age FROM singer", 0.0),
        record("dev-2", "answer", "SELECT name FROM singer", 0.0),
        record("dev-3", "query", "SELECT age, name FROM singer", 0.0),
    ]
    assert rescore(records, tasks) == {"episodes": 4, "strict": 1, "any_columns": 2, "gained": ["dev-1"]}


def test_rescore_does_not_trust_the_saved_reward(db_path):
    task = Task("dev-0", "toy", "q", "SELECT age FROM singer", db_path)
    records = [record("dev-0", "answer", "SELECT name FROM singer", 1.0)]
    assert rescore(records, {"dev-0": task})["strict"] == 0


# ---------- statistics ----------


def test_p_value_of_the_two_smoke_runs():
    assert paired_p_value(4, 0) == pytest.approx(0.125)
    assert paired_p_value(0, 4) == pytest.approx(0.125)


def test_p_value_is_never_above_one():
    assert paired_p_value(8, 9) == pytest.approx(1.0)
    assert paired_p_value(5, 5) == 1.0
    assert paired_p_value(0, 0) == 1.0


def test_a_clear_difference_has_a_small_p_value():
    assert paired_p_value(20, 5) == pytest.approx(0.00408, abs=0.0001)


def test_the_interval_stays_between_zero_and_one():
    for count in (3, 5, 50, 200):
        assert success_interval(count, count)[1] <= 1.0
        assert success_interval(0, count)[0] >= 0.0
