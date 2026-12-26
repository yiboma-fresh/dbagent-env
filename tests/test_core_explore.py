import sqlite3

import pytest

from dbenv.core import DBEnv, truncate
from dbenv.db import run_sql, table_columns, table_foreign_keys
from dbenv.tasks import Task

GOLD_SQL = "SELECT count(*) FROM singer"


@pytest.fixture
def task(tmp_path):
    """One question on a tiny throwaway database with three tables and two foreign keys."""
    path = tmp_path / "toy.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE singer (singer_id INTEGER PRIMARY KEY, name TEXT, age INTEGER);
        INSERT INTO singer VALUES
            (1, 'Joe', 52), (2, 'Tim', 29), (3, 'Ann', NULL),
            (4, 'Rose', 41), (5, 'John', 32), (6, 'Tribal', 25);
        CREATE TABLE concert (concert_id INTEGER PRIMARY KEY, concert_name TEXT, year INTEGER);
        INSERT INTO concert VALUES (1, 'Auditions', 2014), (2, 'Super bootcamp', 2015);
        CREATE TABLE singer_in_concert (
            concert_id INTEGER,
            singer_id INTEGER,
            PRIMARY KEY (concert_id, singer_id),
            FOREIGN KEY (concert_id) REFERENCES concert (concert_id),
            FOREIGN KEY (singer_id) REFERENCES singer (singer_id)
        );
        INSERT INTO singer_in_concert VALUES (1, 1), (1, 2), (2, 3);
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


def singer_count(task):
    return run_sql(task.db_path, "SELECT count(*) FROM singer")


# ---- table_columns and table_foreign_keys ----

def test_table_columns_gives_name_type_and_primary_key_flag(task):
    assert table_columns(task.db_path, "singer") == [
        ("singer_id", "INTEGER", 1),
        ("name", "TEXT", 0),
        ("age", "INTEGER", 0),
    ]


def test_table_foreign_keys_gives_column_other_table_and_other_column(task):
    assert sorted(table_foreign_keys(task.db_path, "singer_in_concert")) == [
        ("concert_id", "concert", "concert_id"),
        ("singer_id", "singer", "singer_id"),
    ]


def test_table_without_foreign_keys_gives_an_empty_list(task):
    assert table_foreign_keys(task.db_path, "singer") == []


# ---- truncate ----

def test_truncate_leaves_short_text_alone():
    assert truncate("hello", max_chars=10) == "hello"
    assert truncate("0123456789", max_chars=10) == "0123456789"


def test_truncate_cuts_long_text_and_says_so():
    text = "a" * 5000
    result = truncate(text, max_chars=100)
    assert len(result) <= 100
    assert result.startswith("aaaa")
    assert "truncated" in result


# ---- describe ----

def test_describe_shows_columns_types_and_primary_key(env):
    observation = env.describe("singer")
    lines = observation.splitlines()
    id_line = [line for line in lines if "singer_id" in line][0]
    name_line = [line for line in lines if "name" in line][0]
    assert "INTEGER" in id_line
    assert "primary key" in id_line
    assert "TEXT" in name_line
    assert "primary key" not in name_line
    assert "age" in observation


def test_describe_shows_foreign_keys_only_when_there_are_some(env):
    with_keys = env.describe("singer_in_concert")
    assert "Foreign keys" in with_keys
    assert "concert.concert_id" in with_keys
    assert "singer.singer_id" in with_keys
    without_keys = env.describe("singer")
    assert "Foreign keys" not in without_keys


def test_describe_ignores_upper_and_lower_case_in_the_table_name(env):
    observation = env.describe("SINGER")
    assert not observation.startswith("Error")
    assert "singer_id" in observation


def test_describe_unknown_table_returns_an_error_with_the_real_table_names(env):
    observation = env.describe("songs")
    assert observation.startswith("Error")
    assert "concert" in observation
    assert "singer_in_concert" in observation
    assert env.step_count == 1
    assert env.done is False


def test_describe_does_not_run_sql_hidden_in_the_table_name(env, task):
    observation = env.describe('singer"); DROP TABLE singer; --')
    assert observation.startswith("Error")
    assert singer_count(task) == [(6,)]


# ---- sample ----

def test_sample_shows_column_names_and_three_rows_by_default(env):
    observation = env.sample("singer")
    assert "singer_id" in observation
    assert "age" in observation
    assert "Joe" in observation
    assert "Ann" in observation
    assert "Rose" not in observation


def test_sample_shows_at_most_five_rows(env):
    observation = env.sample("singer", n=100)
    assert "John" in observation
    assert "Tribal" not in observation


def test_sample_shows_at_least_one_row(env):
    observation = env.sample("singer", n=0)
    assert "Joe" in observation
    assert "Tim" not in observation


def test_sample_unknown_table_returns_an_error(env):
    observation = env.sample("songs")
    assert observation.startswith("Error")
    assert env.step_count == 1
    assert env.done is False


def test_sample_does_not_run_sql_hidden_in_the_table_name(env, task):
    observation = env.sample("singer; DROP TABLE singer")
    assert observation.startswith("Error")
    assert singer_count(task) == [(6,)]


# ---- the rules from step 4a also hold for the new actions ----

def test_new_actions_before_reset_are_a_programming_error():
    env = DBEnv()
    with pytest.raises(RuntimeError):
        env.describe("singer")
    with pytest.raises(RuntimeError):
        env.sample("singer")


def test_new_actions_do_nothing_after_the_episode_is_over(env):
    env.answer(GOLD_SQL)
    assert "over" in env.describe("singer").lower()
    assert "over" in env.sample("singer").lower()
    assert env.step_count == 1
    assert len(env.history) == 1


def test_history_keeps_the_arguments_of_every_action(env):
    env.describe("singer")
    env.sample("singer", n=2)
    env.query("SELECT 1")
    env.answer(GOLD_SQL)
    assert [step["action"] for step in env.history] == ["describe", "sample", "query", "answer"]
    assert [step["arguments"] for step in env.history] == [
        {"table": "singer"},
        {"table": "singer", "n": 2},
        {"sql": "SELECT 1"},
        {"sql": GOLD_SQL},
    ]


# ---- long output ----

def test_long_output_is_truncated(task):
    env = DBEnv(max_chars=200)
    env.reset(task)
    observation = env.query("SELECT name || name || name || name || name || name FROM singer, concert")
    content = observation.rsplit("\n[steps left", 1)[0]
    assert len(content) <= 200
    assert "truncated" in content


def test_default_limit_is_1500_characters(env):
    observation = env.query(
        "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n WHERE x < 20) "
        "SELECT printf('%0200d', x) FROM n"
    )
    content = observation.rsplit("\n[steps left", 1)[0]
    assert len(content) <= 1500
    assert "truncated" in content


def test_step_limit_message_survives_truncation(task):
    env = DBEnv(max_steps=1, max_chars=200)
    env.reset(task)
    observation = env.query("SELECT name || name || name || name || name || name FROM singer, concert")
    assert env.done is True
    assert "truncated" in observation
    assert "limit" in observation.lower()
