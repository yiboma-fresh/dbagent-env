import inspect
import json
import sqlite3

import pytest

from agents.loop import SYSTEM_PROMPT, TOOLS, execute_tool_call, run_llm_episode
from agents.policies import ACTIONS
from dbenv.core import DBEnv
from dbenv.tasks import Task

GOLD_SQL = "SELECT count(*) FROM singer"


def call(name, arguments, call_id):
    """Build one tool call the way an OpenAI-compatible API returns it."""
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def assistant(*tool_calls, content=None):
    """Build one assistant message, with or without tool calls."""
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = list(tool_calls)
    return message


class ScriptedChat:
    """A fake model: it returns prepared messages one by one and remembers what it was asked."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen_lengths = []
        self.seen_tools = []

    def __call__(self, messages, tools):
        self.seen_lengths.append(len(messages))
        self.seen_tools.append(tools)
        return self.replies.pop(0)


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


def good_script():
    """Look at a table, try a query, then submit the right answer."""
    return ScriptedChat(
        [
            assistant(call("describe", {"table": "singer"}, "call_1")),
            assistant(call("query", {"sql": "SELECT count(*) FROM singer"}, "call_2")),
            assistant(call("answer", {"sql": GOLD_SQL}, "call_3")),
        ]
    )


# ---- TOOLS ----

def test_there_is_one_function_tool_per_action():
    assert [tool["function"]["name"] for tool in TOOLS] == ACTIONS
    assert all(tool["type"] == "function" for tool in TOOLS)


def test_every_tool_has_a_description_and_an_object_schema():
    for tool in TOOLS:
        function = tool["function"]
        assert len(function["description"]) > 10
        assert function["parameters"]["type"] == "object"
        for parameter in function["parameters"]["properties"].values():
            assert len(parameter["description"]) > 5


def test_tool_parameters_match_the_methods_of_the_environment():
    for tool in TOOLS:
        function = tool["function"]
        signature = inspect.signature(getattr(DBEnv, function["name"]))
        parameters = [p for p in signature.parameters.values() if p.name != "self"]
        assert set(function["parameters"]["properties"]) == {p.name for p in parameters}
        assert function["parameters"]["required"] == [p.name for p in parameters if p.default is p.empty]


def test_parameter_types():
    types = {}
    for tool in TOOLS:
        for name, parameter in tool["function"]["parameters"]["properties"].items():
            types[(tool["function"]["name"], name)] = parameter["type"]
    assert types == {
        ("describe", "table"): "string",
        ("sample", "table"): "string",
        ("sample", "n"): "integer",
        ("query", "sql"): "string",
        ("answer", "sql"): "string",
    }


def test_tools_can_be_sent_as_json():
    assert json.loads(json.dumps(TOOLS)) == TOOLS


# ---- execute_tool_call ----

def test_execute_tool_call_runs_the_action_and_returns_the_observation(env):
    observation = execute_tool_call(env, call("describe", {"table": "singer"}, "call_1"))
    assert "singer_id" in observation
    assert env.step_count == 1
    assert env.history[-1]["observation"] == observation


def test_execute_tool_call_reads_the_arguments_from_a_json_string(env):
    execute_tool_call(env, call("sample", {"table": "singer", "n": 2}, "call_1"))
    assert env.history[-1]["action"] == "sample"
    assert env.history[-1]["arguments"] == {"table": "singer", "n": 2}


# ---- run_llm_episode ----

def test_a_good_model_gets_reward_one(task):
    chat = good_script()
    record = run_llm_episode(DBEnv(), task, chat)
    assert record["reward"] == 1.0
    assert record["steps"] == 3
    assert record["stop_reason"] == "answered"
    assert chat.replies == []


def test_conversation_starts_with_the_system_prompt_and_the_first_observation(task):
    record = run_llm_episode(DBEnv(max_steps=7), task, good_script())
    system, user = record["messages"][0], record["messages"][1]
    assert system == {"role": "system", "content": SYSTEM_PROMPT.format(max_steps=7)}
    assert "7" in system["content"]
    assert user == {"role": "user", "content": DBEnv().reset(task)}


def test_messages_alternate_between_the_model_and_the_tools(task):
    record = run_llm_episode(DBEnv(), task, good_script())
    assert [message["role"] for message in record["messages"]] == [
        "system", "user", "assistant", "tool", "assistant", "tool", "assistant", "tool",
    ]


def test_each_tool_message_answers_its_call_with_the_observation(task):
    record = run_llm_episode(DBEnv(), task, good_script())
    tool_messages = [message for message in record["messages"] if message["role"] == "tool"]
    assert [message["tool_call_id"] for message in tool_messages] == ["call_1", "call_2", "call_3"]
    assert [message["content"] for message in tool_messages] == [
        step["observation"] for step in record["history"]
    ]


def test_the_model_always_sees_the_whole_conversation_and_the_tools(task):
    chat = good_script()
    run_llm_episode(DBEnv(), task, chat)
    assert chat.seen_lengths == [2, 4, 6]
    assert all(tools == TOOLS for tools in chat.seen_tools)


def test_episode_stops_when_the_model_does_not_call_a_tool(task):
    env = DBEnv()
    chat = ScriptedChat([assistant(content="I think there are three singers.")])
    record = run_llm_episode(env, task, chat)
    assert record["stop_reason"] == "no_tool_call"
    assert record["reward"] == 0.0
    assert record["steps"] == 0
    assert env.done is False
    assert len(record["messages"]) == 3


def test_several_tool_calls_in_one_message_are_run_in_order(task):
    chat = ScriptedChat(
        [
            assistant(
                call("describe", {"table": "singer"}, "call_1"),
                call("sample", {"table": "singer"}, "call_2"),
            ),
            assistant(call("answer", {"sql": GOLD_SQL}, "call_3")),
        ]
    )
    record = run_llm_episode(DBEnv(), task, chat)
    assert record["steps"] == 3
    assert [step["action"] for step in record["history"]] == ["describe", "sample", "answer"]
    assert [message["role"] for message in record["messages"]] == [
        "system", "user", "assistant", "tool", "tool", "assistant", "tool",
    ]


def test_tool_calls_after_the_answer_are_not_run(task):
    chat = ScriptedChat(
        [
            assistant(
                call("answer", {"sql": GOLD_SQL}, "call_1"),
                call("query", {"sql": "SELECT 1"}, "call_2"),
            ),
        ]
    )
    record = run_llm_episode(DBEnv(), task, chat)
    assert record["reward"] == 1.0
    assert record["steps"] == 1
    assert [message["role"] for message in record["messages"]].count("tool") == 1


def test_episode_stops_at_the_step_limit(task):
    chat = ScriptedChat([assistant(call("query", {"sql": "SELECT 1"}, f"call_{i}")) for i in range(5)])
    record = run_llm_episode(DBEnv(max_steps=2), task, chat)
    assert record["stop_reason"] == "step_limit"
    assert record["reward"] == 0.0
    assert record["steps"] == 2
    assert len(chat.replies) == 3


def test_record_keeps_the_task_id_and_the_history(task):
    env = DBEnv()
    record = run_llm_episode(env, task, good_script())
    assert record["task_id"] == "dev-0"
    assert record["history"] == env.history
    assert len(record["history"]) == 3
