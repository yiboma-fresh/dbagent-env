import json
import sqlite3

import pytest

from agents.loop import run_llm_episode
from dbenv.core import DBEnv
from dbenv.tasks import Task
from eval.records import format_episode, load_records, save_records, summarize

GOLD_SQL = "SELECT count(*) FROM singer"


def record(task_id, reward, steps, stop_reason, format_errors=0, prompt_tokens=0, completion_tokens=0):
    """Build a small record with only the fields summarize needs."""
    return {
        "task_id": task_id,
        "reward": reward,
        "steps": steps,
        "stop_reason": stop_reason,
        "format_errors": format_errors,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }


RECORDS = [
    record("dev-1", 1.0, 3, "answered", 0, 1000, 50),
    record("dev-2", 0.0, 10, "step_limit", 2, 9000, 400),
    record("dev-3", 0.0, 4, "answered", 0, 2000, 80),
    record("dev-4", 1.0, 5, "answered", 1, 3000, 90),
]


# ---- save_records and load_records ----

def test_what_is_saved_can_be_loaded_again(tmp_path):
    path = tmp_path / "run.jsonl"
    save_records(RECORDS, path)
    assert load_records(path) == RECORDS


def test_file_has_one_json_object_per_line(tmp_path):
    path = tmp_path / "run.jsonl"
    save_records(RECORDS, path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4
    assert [json.loads(line)["task_id"] for line in lines] == ["dev-1", "dev-2", "dev-3", "dev-4"]


def test_save_creates_missing_folders(tmp_path):
    path = tmp_path / "runs" / "smoke" / "run.jsonl"
    save_records(RECORDS, path)
    assert path.exists()


def test_text_that_is_not_english_stays_readable_in_the_file(tmp_path):
    path = tmp_path / "run.jsonl"
    save_records([{"task_id": "dev-1", "note": "李娜 Müller"}], path)
    assert "李娜 Müller" in path.read_text(encoding="utf-8")
    assert load_records(path) == [{"task_id": "dev-1", "note": "李娜 Müller"}]


def test_saving_again_replaces_the_file(tmp_path):
    path = tmp_path / "run.jsonl"
    save_records(RECORDS, path)
    save_records(RECORDS[:1], path)
    assert load_records(path) == RECORDS[:1]


# ---- summarize ----

def test_summarize_reports_the_numbers_of_a_run():
    assert summarize(RECORDS) == {
        "episodes": 4,
        "success_rate": 0.5,
        "mean_steps": 5.5,
        "stop_reasons": {"answered": 3, "step_limit": 1},
        "format_errors": 3,
        "prompt_tokens": 15000,
        "completion_tokens": 620,
    }


def test_summarize_needs_at_least_one_record():
    with pytest.raises(ValueError):
        summarize([])


# ---- format_episode ----

class ScriptedChat:
    def __init__(self, replies):
        self.replies = list(replies)

    def __call__(self, messages, tools):
        return self.replies.pop(0)


def call(name, arguments, call_id):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


@pytest.fixture
def played(tmp_path):
    """A real record: one episode played by a scripted model on a toy database."""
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
    task = Task("dev-0", "toy", "How many singers are there?", GOLD_SQL, path)
    chat = ScriptedChat(
        [
            {"role": "assistant", "content": "Let me look at the table.", "tool_calls": [call("describe", {"table": "singer"}, "call_1")]},
            {"role": "assistant", "content": None, "tool_calls": [call("answer", {"sql": GOLD_SQL}, "call_2")]},
        ]
    )
    return run_llm_episode(DBEnv(), task, chat)


def test_format_episode_shows_the_whole_conversation_in_order(played):
    text = format_episode(played)
    positions = [
        text.index("dev-0"),
        text.index("How many singers are there?"),
        text.index("Let me look at the table."),
        text.index("describe"),
        text.index("singer_id"),
        text.index("answer"),
        text.index("Answer submitted."),
    ]
    assert positions == sorted(positions)


def test_format_episode_ends_with_the_result(played):
    last_line = format_episode(played).splitlines()[-1]
    assert "1.0" in last_line
    assert "answered" in last_line


def test_format_episode_leaves_out_the_system_prompt(played):
    assert "You answer questions about a SQLite database" not in format_episode(played)


def test_a_played_record_survives_saving_and_loading(played, tmp_path):
    path = tmp_path / "run.jsonl"
    save_records([played], path)
    assert load_records(path) == [played]
    assert format_episode(load_records(path)[0]) == format_episode(played)
