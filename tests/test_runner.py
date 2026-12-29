import json
import sqlite3
from pathlib import Path

import pytest

from agents.loop import execute_tool_call
from dbenv.core import DBEnv, steps_left_line
from dbenv.tasks import Task
from eval.records import load_records, success_interval
from eval.runner import append_record, check_config, run_all

ROOT = Path(__file__).resolve().parent.parent


def make(task_id):
    return Task(task_id, "toy", f"question {task_id}", "SELECT 1", "toy.sqlite")


class FakeRun:
    """Stands in for one episode. It remembers which tasks were played and can break on one of them."""

    def __init__(self, breaks_on=None):
        self.played = []
        self.breaks_on = breaks_on

    def __call__(self, task):
        if task.task_id == self.breaks_on:
            raise ConnectionError("the network is down")
        self.played.append(task.task_id)
        return {"task_id": task.task_id, "reward": 1.0}


def ids(records):
    return [record["task_id"] for record in records]


# ---------- every script can at least be compiled ----------


def test_every_python_file_compiles():
    for folder in ("agents", "data", "dbenv", "eval", "practice"):
        for path in (ROOT / folder).glob("*.py"):
            compile(path.read_text(encoding="utf-8"), str(path), "exec")


# ---------- steps left, also on format errors ----------


def test_steps_left_line_has_two_forms():
    assert steps_left_line(9) == "[steps left: 9]"
    assert steps_left_line(1) == "[steps left: 1 - call answer now]"


def test_a_format_error_also_ends_with_the_steps_left(tmp_path):
    path = tmp_path / "toy.sqlite"
    sqlite3.connect(path).executescript("CREATE TABLE singer (id INTEGER);")
    env = DBEnv(max_steps=3)
    env.reset(Task("dev-0", "toy", "How many?", "SELECT count(*) FROM singer", path))
    bad_call = {"id": "call_1", "type": "function", "function": {"name": "nope", "arguments": "{}"}}

    observation = execute_tool_call(env, bad_call)
    assert observation.startswith("Format error")
    assert observation.splitlines()[-1] == "[steps left: 3]"

    env.query("SELECT 1")
    env.query("SELECT 1")
    assert execute_tool_call(env, bad_call).splitlines()[-1] == "[steps left: 1 - call answer now]"
    assert env.step_count == 2


# ---------- append_record ----------


def test_append_adds_a_line_and_keeps_the_old_ones(tmp_path):
    path = tmp_path / "runs" / "a.jsonl"
    append_record({"task_id": "dev-1", "note": "李娜"}, path)
    append_record({"task_id": "dev-2"}, path)
    assert load_records(path) == [{"task_id": "dev-1", "note": "李娜"}, {"task_id": "dev-2"}]
    assert "李娜" in path.read_text(encoding="utf-8")


# ---------- run_all ----------


def test_run_all_plays_every_task_and_saves_it(tmp_path):
    path = tmp_path / "a.jsonl"
    records = run_all([make("a"), make("b")], FakeRun(), path)
    assert ids(records) == ["a", "b"]
    assert load_records(path) == records


def test_run_all_does_not_play_finished_tasks_again(tmp_path):
    path = tmp_path / "a.jsonl"
    run_all([make("a"), make("b")], FakeRun(), path)
    second = FakeRun()
    records = run_all([make("a"), make("b"), make("c")], second, path)
    assert second.played == ["c"]
    assert ids(records) == ["a", "b", "c"]
    assert ids(load_records(path)) == ["a", "b", "c"]


def test_after_a_crash_the_finished_tasks_are_on_disk_and_the_run_can_go_on(tmp_path):
    path = tmp_path / "a.jsonl"
    tasks = [make("a"), make("b"), make("c")]
    with pytest.raises(ConnectionError):
        run_all(tasks, FakeRun(breaks_on="c"), path)
    assert ids(load_records(path)) == ["a", "b"]

    second = FakeRun()
    assert ids(run_all(tasks, second, path)) == ["a", "b", "c"]
    assert second.played == ["c"]


# ---------- check_config ----------


def test_the_first_run_writes_its_settings_next_to_the_records(tmp_path):
    path = tmp_path / "runs" / "a.jsonl"
    check_config({"model": "m1", "max_steps": 10}, path)
    saved = json.loads((tmp_path / "runs" / "a.config.json").read_text(encoding="utf-8"))
    assert saved == {"model": "m1", "max_steps": 10}


def test_the_same_settings_may_continue(tmp_path):
    path = tmp_path / "a.jsonl"
    check_config({"model": "m1"}, path)
    append_record({"task_id": "dev-1"}, path)
    check_config({"model": "m1"}, path)


def test_other_settings_are_refused_and_the_difference_is_named(tmp_path):
    path = tmp_path / "a.jsonl"
    check_config({"model": "m1", "max_steps": 10}, path)
    with pytest.raises(ValueError, match="max_steps") as error:
        check_config({"model": "m1", "max_steps": 15}, path)
    assert "model" not in str(error.value)
    saved = json.loads((tmp_path / "a.config.json").read_text(encoding="utf-8"))
    assert saved["max_steps"] == 10


def test_records_without_settings_are_refused(tmp_path):
    path = tmp_path / "old.jsonl"
    append_record({"task_id": "dev-1"}, path)
    with pytest.raises(ValueError):
        check_config({"model": "m1"}, path)
    assert not (tmp_path / "old.config.json").exists()


# ---------- success_interval ----------


def test_interval_for_the_second_smoke_run():
    low, high = success_interval(41, 50)
    assert low == pytest.approx(0.692, abs=0.001)
    assert high == pytest.approx(0.902, abs=0.001)


def test_more_episodes_give_a_narrower_interval():
    low_50, high_50 = success_interval(40, 50)
    low_200, high_200 = success_interval(160, 200)
    assert high_200 - low_200 < 0.6 * (high_50 - low_50)


def test_zero_successes_do_not_mean_zero_uncertainty():
    low, high = success_interval(0, 200)
    assert low == pytest.approx(0.0, abs=1e-9)
    assert high == pytest.approx(0.0188, abs=0.0005)
