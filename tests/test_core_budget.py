import sqlite3

import pytest

from dbenv.core import DBEnv
from dbenv.tasks import Task

GOLD_SQL = "SELECT count(*) FROM singer"


@pytest.fixture
def task(tmp_path):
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
    return Task("dev-0", "toy", "How many singers are there?", GOLD_SQL, path)


def last_line(observation):
    return observation.splitlines()[-1]


def test_every_observation_ends_with_the_steps_that_are_left(task):
    env = DBEnv(max_steps=10)
    env.reset(task)
    assert last_line(env.query("SELECT name FROM singer")) == "[steps left: 9]"
    assert last_line(env.describe("singer")) == "[steps left: 8]"
    assert last_line(env.sample("singer")) == "[steps left: 7]"


def test_errors_also_show_the_steps_that_are_left(task):
    env = DBEnv(max_steps=10)
    env.reset(task)
    observation = env.query("SELECT nope FROM singer")
    assert observation.startswith("Error")
    assert last_line(observation) == "[steps left: 9]"
    assert last_line(env.describe("no_such_table")) == "[steps left: 8]"


def test_with_one_step_left_the_model_is_told_to_answer(task):
    env = DBEnv(max_steps=3)
    env.reset(task)
    env.query("SELECT 1")
    observation = env.query("SELECT 2")
    assert "steps left: 1" in last_line(observation)
    assert "answer" in last_line(observation)


def test_the_last_step_says_the_limit_is_reached_and_nothing_about_steps_left(task):
    env = DBEnv(max_steps=2)
    env.reset(task)
    env.query("SELECT 1")
    observation = env.query("SELECT 2")
    assert "Step limit reached" in observation
    assert "steps left" not in observation


def test_answer_says_nothing_about_steps_left(task):
    env = DBEnv(max_steps=10)
    env.reset(task)
    assert env.answer(GOLD_SQL) == "Answer submitted. The episode is over."


def test_history_keeps_the_same_text_the_model_saw(task):
    env = DBEnv(max_steps=10)
    env.reset(task)
    observation = env.query("SELECT 1")
    assert env.history[-1]["observation"] == observation


def test_long_output_is_cut_but_the_steps_left_line_survives(task):
    env = DBEnv(max_steps=10, max_chars=200)
    env.reset(task)
    observation = env.query("SELECT a.name || a.name || a.name || a.name || a.name || a.name FROM singer AS a, singer AS b, singer AS c")
    assert "truncated" in observation
    assert last_line(observation) == "[steps left: 9]"


def test_a_new_episode_starts_counting_again(task):
    env = DBEnv(max_steps=10)
    env.reset(task)
    env.query("SELECT 1")
    env.query("SELECT 2")
    env.reset(task)
    assert last_line(env.query("SELECT 1")) == "[steps left: 9]"
