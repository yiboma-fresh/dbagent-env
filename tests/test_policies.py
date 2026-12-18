import random
import sqlite3

import pytest

from agents.policies import ACTIONS, BAD_TABLE, oracle_policy, random_policy, run_episode
from dbenv.core import DBEnv
from dbenv.tasks import Task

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
        CREATE TABLE concert (concert_id INTEGER PRIMARY KEY, year INTEGER);
        INSERT INTO concert VALUES (1, 2014), (2, 2015);
        """
    )
    conn.commit()
    conn.close()
    return Task("dev-0", "toy", "How many singers are there?", GOLD_SQL, path)


@pytest.fixture
def env(task):
    env = DBEnv()
    env.reset(task)
    return env


# ---- oracle ----

def test_oracle_submits_the_gold_sql(env, task):
    assert oracle_policy(env, task, random.Random(0)) == ("answer", {"sql": GOLD_SQL})


def test_oracle_episode_gets_reward_one_in_one_step(task):
    record = run_episode(DBEnv(), task, oracle_policy, random.Random(0))
    assert record["reward"] == 1.0
    assert record["steps"] == 1


# ---- run_episode ----

def test_record_has_the_task_id_reward_steps_and_history(task):
    record = run_episode(DBEnv(), task, oracle_policy, random.Random(0))
    assert record["task_id"] == "dev-0"
    assert record["history"] == [
        {"action": "answer", "arguments": {"sql": GOLD_SQL}, "observation": "Answer submitted. The episode is over."}
    ]


def test_one_environment_can_play_many_episodes(task):
    env = DBEnv()
    rng = random.Random(0)
    first = run_episode(env, task, random_policy, rng)
    second = run_episode(env, task, oracle_policy, rng)
    assert first["steps"] == len(first["history"])
    assert second["reward"] == 1.0
    assert second["steps"] == 1
    assert len(second["history"]) == 1


def test_records_of_earlier_episodes_are_not_changed_by_later_ones(task):
    env = DBEnv()
    rng = random.Random(3)
    first = run_episode(env, task, random_policy, rng)
    steps_before = len(first["history"])
    run_episode(env, task, random_policy, rng)
    assert len(first["history"]) == steps_before


# ---- random ----

def test_random_policy_returns_a_known_action_with_fitting_arguments(env, task):
    rng = random.Random(0)
    for _ in range(200):
        action, arguments = random_policy(env, task, rng)
        assert action in ACTIONS
        if action in ("describe", "sample"):
            assert list(arguments) == ["table"]
        else:
            assert list(arguments) == ["sql"]


def test_random_policy_uses_every_action_and_every_table(env, task):
    rng = random.Random(0)
    actions = set()
    tables = set()
    for _ in range(300):
        action, arguments = random_policy(env, task, rng)
        actions.add(action)
        if "table" in arguments:
            tables.add(arguments["table"])
    assert actions == set(ACTIONS)
    assert tables == {"concert", "singer", BAD_TABLE}


def test_random_policy_is_the_same_for_the_same_seed(task):
    first = run_episode(DBEnv(), task, random_policy, random.Random(7))
    second = run_episode(DBEnv(), task, random_policy, random.Random(7))
    assert first == second


def test_random_episodes_always_end_and_keep_the_rules(task):
    env = DBEnv()
    saw_an_error = False
    saw_the_step_limit = False
    for seed in range(100):
        record = run_episode(env, task, random_policy, random.Random(seed))
        assert env.done is True
        assert 1 <= record["steps"] <= env.max_steps
        assert record["reward"] in (0.0, 1.0)
        assert len(record["history"]) == record["steps"]
        for step in record["history"]:
            if step["observation"].startswith("Error"):
                saw_an_error = True
            if "Step limit reached" in step["observation"]:
                saw_the_step_limit = True
    assert saw_an_error
    assert saw_the_step_limit


def test_random_policy_does_not_solve_the_toy_question(task):
    env = DBEnv()
    rewards = [run_episode(env, task, random_policy, random.Random(seed))["reward"] for seed in range(100)]
    assert sum(rewards) == 0.0
