import sqlite3

import pytest

from dbenv.core import DBEnv, format_rows
from dbenv.db import list_tables, run_sql
from dbenv.tasks import Task

ENDLESS_SQL = (
    "WITH RECURSIVE counter(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM counter) "
    "SELECT count(*) FROM counter"
)
GOLD_SQL = "SELECT count(*) FROM singer"


@pytest.fixture
def task(tmp_path):
    """One question on a tiny throwaway database with two tables."""
    path = tmp_path / "toy.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE singer (singer_id INTEGER PRIMARY KEY, name TEXT, age INTEGER);
        INSERT INTO singer VALUES (1, 'Joe', 52), (2, 'Tim', 29), (3, 'Ann', NULL);
        CREATE TABLE concert (concert_id INTEGER PRIMARY KEY AUTOINCREMENT, year INTEGER);
        INSERT INTO concert (year) VALUES (2014), (2015);
        """
    )
    conn.commit()
    conn.close()
    return Task("dev-0", "toy", "How many singers are there?", GOLD_SQL, path)


@pytest.fixture
def env(task):
    """An environment that has already been reset on the task."""
    env = DBEnv()
    env.reset(task)
    return env


# ---- list_tables ----

def test_list_tables_is_sorted_and_hides_sqlite_internal_tables(task):
    assert list_tables(task.db_path) == ["concert", "singer"]


def test_list_tables_on_a_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        list_tables(tmp_path / "nope.sqlite")


# ---- format_rows ----

def test_format_rows_puts_one_row_per_line_and_then_the_count():
    text = format_rows([(1, "Joe"), (2, "Tim")])
    lines = text.splitlines()
    assert len(lines) == 3
    assert "Joe" in lines[0]
    assert "Tim" in lines[1]
    assert "2" in lines[2]


def test_format_rows_with_no_rows_says_zero():
    text = format_rows([])
    assert len(text.splitlines()) == 1
    assert "0" in text


def test_format_rows_shows_only_the_first_rows_and_says_how_many_there_are():
    rows = [(i,) for i in range(100, 157)]
    lines = format_rows(rows, max_rows=20).splitlines()
    assert len(lines) == 21
    assert "100" in lines[0]
    assert "119" in lines[19]
    assert "57" in lines[20]
    assert "20" in lines[20]


# ---- reset ----

def test_reset_returns_the_question_and_the_table_names(task):
    env = DBEnv()
    observation = env.reset(task)
    assert "How many singers are there?" in observation
    assert "singer" in observation
    assert "concert" in observation
    assert "sqlite_sequence" not in observation


def test_reset_starts_a_clean_episode(env):
    assert env.step_count == 0
    assert env.done is False
    assert env.reward == 0.0
    assert env.history == []


def test_acting_before_reset_is_a_programming_error():
    env = DBEnv()
    with pytest.raises(RuntimeError):
        env.query("SELECT 1")
    with pytest.raises(RuntimeError):
        env.answer("SELECT 1")


# ---- query ----

def test_query_returns_the_rows_and_counts_one_step(env):
    observation = env.query("SELECT name FROM singer WHERE age > 40")
    assert "Joe" in observation
    assert "Tim" not in observation
    assert env.step_count == 1
    assert env.done is False
    assert env.reward == 0.0


def test_query_with_bad_sql_returns_the_error_and_the_episode_goes_on(env):
    observation = env.query("SELECT nope FROM singer")
    assert observation.startswith("Error")
    assert "nope" in observation
    assert env.step_count == 1
    assert env.done is False


def test_query_that_is_not_a_select_returns_an_error_and_changes_nothing(env, task):
    observation = env.query("DELETE FROM singer")
    assert observation.startswith("Error")
    assert env.step_count == 1
    assert env.done is False
    assert run_sql(task.db_path, "SELECT count(*) FROM singer") == [(3,)]


def test_query_that_times_out_returns_an_error_and_the_episode_goes_on(task):
    env = DBEnv(timeout_s=0.2)
    env.reset(task)
    observation = env.query(ENDLESS_SQL)
    assert observation.startswith("Error")
    assert env.step_count == 1
    assert env.done is False


# ---- answer ----

def test_correct_answer_ends_the_episode_with_reward_one(env):
    env.answer("SELECT count(singer_id) FROM singer")
    assert env.done is True
    assert env.reward == 1.0
    assert env.step_count == 1


def test_wrong_answer_ends_the_episode_with_reward_zero(env):
    env.answer("SELECT count(age) FROM singer")
    assert env.done is True
    assert env.reward == 0.0


def test_answer_with_broken_sql_ends_the_episode_with_reward_zero(env):
    env.answer("SELECT nope FROM singer")
    assert env.done is True
    assert env.reward == 0.0


# ---- after the episode is over ----

def test_nothing_changes_after_the_episode_is_over(env):
    env.answer("SELECT count(age) FROM singer")
    history_before = list(env.history)

    observation = env.query("SELECT name FROM singer")
    assert "over" in observation.lower()
    assert "Joe" not in observation

    env.answer(GOLD_SQL)
    assert env.reward == 0.0
    assert env.step_count == 1
    assert env.history == history_before


# ---- step limit ----

def test_running_out_of_steps_ends_the_episode_with_reward_zero(task):
    env = DBEnv(max_steps=3)
    env.reset(task)
    env.query("SELECT 1")
    env.query("SELECT 2")
    assert env.done is False
    observation = env.query("SELECT 3")
    assert env.done is True
    assert env.reward == 0.0
    assert env.step_count == 3
    assert "limit" in observation.lower()


def test_answer_on_the_last_step_still_counts(task):
    env = DBEnv(max_steps=3)
    env.reset(task)
    env.query("SELECT 1")
    env.query("SELECT 2")
    observation = env.answer(GOLD_SQL)
    assert env.done is True
    assert env.reward == 1.0
    assert "limit" not in observation.lower()


# ---- history ----

def test_history_records_every_step_in_order(env):
    first = env.query("SELECT name FROM singer WHERE age > 40")
    second = env.answer(GOLD_SQL)
    assert env.history == [
        {"action": "query", "arguments": {"sql": "SELECT name FROM singer WHERE age > 40"}, "observation": first},
        {"action": "answer", "arguments": {"sql": GOLD_SQL}, "observation": second},
    ]


def test_reset_clears_the_previous_episode(env, task):
    env.query("SELECT 1")
    env.answer(GOLD_SQL)
    env.reset(task)
    assert env.step_count == 0
    assert env.done is False
    assert env.reward == 0.0
    assert env.history == []


def test_two_environments_do_not_share_state(task):
    env_a = DBEnv()
    env_b = DBEnv()
    env_a.reset(task)
    env_b.reset(task)
    env_a.query("SELECT 1")
    assert env_a.step_count == 1
    assert env_b.step_count == 0
    assert env_b.history == []
