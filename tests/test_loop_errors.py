import json
import sqlite3

import pytest

from agents.loop import execute_tool_call, parse_tool_call, run_llm_episode
from dbenv.core import DBEnv
from dbenv.tasks import Task

GOLD_SQL = "SELECT count(*) FROM singer"


def call(name, arguments, call_id="call_1"):
    """Build one tool call. `arguments` can be a dict, or a raw string to send broken JSON."""
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments)
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def assistant(*tool_calls, content=None):
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = list(tool_calls)
    return message


class ScriptedChat:
    """A fake model: it returns prepared messages one by one."""

    def __init__(self, replies):
        self.replies = list(replies)

    def __call__(self, messages, tools):
        return self.replies.pop(0)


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


@pytest.fixture
def env(task):
    env = DBEnv()
    env.reset(task)
    return env


# ---- parse_tool_call: calls that are fine ----

def test_parse_returns_the_name_and_the_arguments():
    assert parse_tool_call(call("query", {"sql": "SELECT 1"})) == ("query", {"sql": "SELECT 1"})


def test_parse_accepts_an_optional_argument_given_or_left_out():
    assert parse_tool_call(call("sample", {"table": "singer"})) == ("sample", {"table": "singer"})
    assert parse_tool_call(call("sample", {"table": "singer", "n": 2})) == ("sample", {"table": "singer", "n": 2})


# ---- parse_tool_call: calls that are not ----

def test_parse_rejects_an_unknown_tool_and_lists_the_real_ones():
    with pytest.raises(ValueError) as error:
        parse_tool_call(call("drop_table", {"table": "singer"}))
    assert "drop_table" in str(error.value)
    assert "describe" in str(error.value)


@pytest.mark.parametrize("name", ["reset", "_finish_step", "_find_table", "__init__", "history"])
def test_parse_rejects_everything_on_the_environment_that_is_not_a_tool(name):
    with pytest.raises(ValueError):
        parse_tool_call(call(name, {}))


@pytest.mark.parametrize("arguments", ['{"table": ', "", "table=singer"])
def test_parse_rejects_arguments_that_are_not_json(arguments):
    with pytest.raises(ValueError) as error:
        parse_tool_call(call("describe", arguments))
    assert "JSON" in str(error.value)


@pytest.mark.parametrize("arguments", ['["singer"]', '"singer"', "3", "null"])
def test_parse_rejects_json_that_is_not_an_object(arguments):
    with pytest.raises(ValueError):
        parse_tool_call(call("describe", arguments))


def test_parse_rejects_a_missing_argument_and_names_it():
    with pytest.raises(ValueError) as error:
        parse_tool_call(call("describe", {}))
    assert "table" in str(error.value)


def test_parse_rejects_an_unknown_argument_and_names_it():
    with pytest.raises(ValueError) as error:
        parse_tool_call(call("describe", {"table": "singer", "tabel": "singer"}))
    assert "tabel" in str(error.value)


@pytest.mark.parametrize(
    "name, arguments",
    [
        ("describe", {"table": 5}),
        ("describe", {"table": None}),
        ("query", {"sql": ["SELECT 1"]}),
        ("sample", {"table": "singer", "n": "2"}),
        ("sample", {"table": "singer", "n": 2.5}),
        ("sample", {"table": "singer", "n": True}),
    ],
)
def test_parse_rejects_arguments_of_the_wrong_type(name, arguments):
    with pytest.raises(ValueError):
        parse_tool_call(call(name, arguments))


# ---- execute_tool_call ----

def test_a_bad_call_returns_a_format_error_and_does_not_touch_the_environment(env):
    observation = execute_tool_call(env, call("describe", {"tabel": "singer"}))
    assert observation.startswith("Format error")
    assert env.step_count == 0
    assert env.history == []


def test_a_hidden_method_cannot_be_called_as_a_tool(env):
    observation = execute_tool_call(
        env, call("_finish_step", {"action": "answer", "arguments": {}, "observation": "fake"})
    )
    assert observation.startswith("Format error")
    assert env.history == []


# ---- run_llm_episode ----

def test_a_good_run_has_no_format_errors(task):
    chat = ScriptedChat(
        [
            assistant(call("describe", {"table": "singer"}, "call_1")),
            assistant(call("answer", {"sql": GOLD_SQL}, "call_2")),
        ]
    )
    record = run_llm_episode(DBEnv(), task, chat)
    assert record["turns"] == 2
    assert record["steps"] == 2
    assert record["format_errors"] == 0
    assert record["stop_reason"] == "answered"


def test_after_a_bad_call_the_model_is_told_and_the_episode_goes_on(task):
    chat = ScriptedChat(
        [
            assistant(call("describe", {"tabel": "singer"}, "call_1")),
            assistant(call("answer", {"sql": GOLD_SQL}, "call_2")),
        ]
    )
    record = run_llm_episode(DBEnv(), task, chat)
    error_message = record["messages"][3]
    assert error_message["role"] == "tool"
    assert error_message["tool_call_id"] == "call_1"
    assert error_message["content"].startswith("Format error")
    assert record["reward"] == 1.0
    assert record["turns"] == 2
    assert record["steps"] == 1
    assert record["format_errors"] == 1


def test_broken_json_and_unknown_tools_do_not_crash_the_run(task):
    chat = ScriptedChat(
        [
            assistant(call("describe", '{"table": ', "call_1")),
            assistant(call("reset", {}, "call_2")),
            assistant(call("answer", {"sql": GOLD_SQL}, "call_3")),
        ]
    )
    record = run_llm_episode(DBEnv(), task, chat)
    assert record["reward"] == 1.0
    assert record["format_errors"] == 2
    assert record["steps"] == 1


def test_good_and_bad_calls_in_one_message_both_get_an_answer(task):
    chat = ScriptedChat(
        [
            assistant(
                call("describe", {"table": "singer"}, "call_1"),
                call("sample", {"table": "singer", "n": "three"}, "call_2"),
            ),
            assistant(call("answer", {"sql": GOLD_SQL}, "call_3")),
        ]
    )
    record = run_llm_episode(DBEnv(), task, chat)
    tool_messages = [message for message in record["messages"] if message["role"] == "tool"]
    assert [message["tool_call_id"] for message in tool_messages] == ["call_1", "call_2", "call_3"]
    assert tool_messages[1]["content"].startswith("Format error")
    assert record["steps"] == 2
    assert record["format_errors"] == 1


def test_a_model_that_only_makes_bad_calls_runs_out_of_turns(task):
    env = DBEnv(max_steps=3)
    chat = ScriptedChat([assistant(call("describe", {"tabel": "singer"}, f"call_{i}")) for i in range(10)])
    record = run_llm_episode(env, task, chat)
    assert record["stop_reason"] == "turn_limit"
    assert record["turns"] == 3
    assert record["steps"] == 0
    assert record["format_errors"] == 3
    assert record["reward"] == 0.0
    assert env.done is False
    assert len(chat.replies) == 7


def test_stopping_to_talk_after_some_tool_calls_is_still_no_tool_call(task):
    chat = ScriptedChat(
        [
            assistant(call("describe", {"table": "singer"}, "call_1")),
            assistant(content="There are three singers."),
        ]
    )
    record = run_llm_episode(DBEnv(), task, chat)
    assert record["stop_reason"] == "no_tool_call"
    assert record["turns"] == 2
    assert record["steps"] == 1


def test_step_limit_and_turn_limit_are_told_apart(task):
    chat = ScriptedChat([assistant(call("query", {"sql": "SELECT 1"}, f"call_{i}")) for i in range(5)])
    record = run_llm_episode(DBEnv(max_steps=2), task, chat)
    assert record["stop_reason"] == "step_limit"
    assert record["turns"] == 2
    assert record["format_errors"] == 0
