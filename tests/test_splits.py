import pytest

from dbenv.tasks import Task, normalize_sql, pick_eval, select_by_ids


def make(task_id, sql, db_id="toy"):
    return Task(task_id, db_id, f"question {task_id}", sql, f"{db_id}.sqlite")


def ids(tasks):
    return [task.task_id for task in tasks]


def always(task):
    return True


# ---------- normalize_sql ----------


def test_normalize_ignores_case_spaces_and_a_final_semicolon():
    assert normalize_sql("SELECT  Name\nFROM Singer ;") == normalize_sql("select name from singer")


def test_normalize_keeps_different_queries_apart():
    assert normalize_sql("SELECT name FROM singer") != normalize_sql("SELECT age FROM singer")


# ---------- pick_eval ----------


def test_the_first_tasks_are_skipped_and_the_order_is_kept():
    ordered = [make("a", "SELECT 1"), make("b", "SELECT 2"), make("c", "SELECT 3"), make("d", "SELECT 4")]
    assert ids(pick_eval(ordered, skip=1, count=2, is_usable=always)) == ["b", "c"]


def test_a_question_that_shares_its_gold_with_a_skipped_one_is_left_out():
    ordered = [make("smoke", "SELECT 1"), make("twin", "select  1;"), make("other", "SELECT 2")]
    assert ids(pick_eval(ordered, skip=1, count=1, is_usable=always)) == ["other"]


def test_only_the_first_of_two_twins_is_kept():
    ordered = [make("a", "SELECT 1"), make("b", "SELECT 1"), make("c", "SELECT 2")]
    assert ids(pick_eval(ordered, skip=0, count=2, is_usable=always)) == ["a", "c"]


def test_the_same_sql_on_another_database_is_not_a_twin():
    ordered = [make("a", "SELECT count(*) FROM singer", "db1"), make("b", "SELECT count(*) FROM singer", "db2")]
    assert ids(pick_eval(ordered, skip=0, count=2, is_usable=always)) == ["a", "b"]


def test_unusable_tasks_are_left_out():
    ordered = [make("a", "SELECT 1"), make("bad", "SELECT 2"), make("c", "SELECT 3")]
    picked = pick_eval(ordered, skip=0, count=2, is_usable=lambda task: task.task_id != "bad")
    assert ids(picked) == ["a", "c"]


def test_it_stops_as_soon_as_there_are_enough():
    checked = []

    def is_usable(task):
        checked.append(task.task_id)
        return True

    ordered = [make("a", "SELECT 1"), make("b", "SELECT 2"), make("c", "SELECT 3")]
    assert ids(pick_eval(ordered, skip=0, count=2, is_usable=is_usable)) == ["a", "b"]
    assert "c" not in checked


def test_too_few_usable_tasks_is_an_error():
    ordered = [make("a", "SELECT 1"), make("b", "SELECT 1")]
    with pytest.raises(ValueError):
        pick_eval(ordered, skip=0, count=2, is_usable=always)


# ---------- select_by_ids ----------


def test_tasks_come_back_in_the_order_of_the_ids():
    tasks = [make("a", "SELECT 1"), make("b", "SELECT 2"), make("c", "SELECT 3")]
    assert ids(select_by_ids(tasks, ["c", "a"])) == ["c", "a"]


def test_an_unknown_id_is_an_error_that_names_the_id():
    with pytest.raises(ValueError, match="dev-9999"):
        select_by_ids([make("a", "SELECT 1")], ["a", "dev-9999"])
