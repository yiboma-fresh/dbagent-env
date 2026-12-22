import json
import sqlite3
from types import SimpleNamespace

import pytest

from agents.client import ApiChat, message_to_dict
from agents.loop import TOOLS, run_llm_episode
from dbenv.core import DBEnv
from dbenv.tasks import Task

GOLD_SQL = "SELECT count(*) FROM singer"


def sdk_message(content=None, calls=()):
    """Build a message object shaped like the one the OpenAI SDK returns (attributes, not keys)."""
    tool_calls = [
        SimpleNamespace(id=call_id, type="function", function=SimpleNamespace(name=name, arguments=arguments))
        for call_id, name, arguments in calls
    ]
    return SimpleNamespace(role="assistant", content=content, tool_calls=tool_calls or None)


def sdk_response(message, prompt_tokens=100, completion_tokens=10):
    usage = SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


class FakeClient:
    """Stands in for OpenAI(...): returns prepared responses and remembers every request."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **request):
        # keep a copy of the message list as it was at this moment: the caller keeps adding to it
        self.requests.append({**request, "messages": list(request["messages"])})
        return self.responses.pop(0)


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


# ---- message_to_dict ----

def test_message_with_a_tool_call_becomes_a_plain_dict():
    message = sdk_message(calls=[("call_1", "describe", '{"table": "singer"}')])
    assert message_to_dict(message) == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "describe", "arguments": '{"table": "singer"}'}}
        ],
    }


def test_message_with_only_text_has_no_tool_calls_key():
    assert message_to_dict(sdk_message(content="Three singers.")) == {"role": "assistant", "content": "Three singers."}


def test_message_with_two_tool_calls_keeps_their_order():
    message = sdk_message(
        calls=[("call_1", "describe", '{"table": "singer"}'), ("call_2", "sample", '{"table": "singer"}')]
    )
    result = message_to_dict(message)
    assert [tool_call["id"] for tool_call in result["tool_calls"]] == ["call_1", "call_2"]


def test_result_can_be_saved_as_json():
    message = sdk_message(content="", calls=[("call_1", "query", '{"sql": "SELECT 1"}')])
    result = message_to_dict(message)
    assert json.loads(json.dumps(result)) == result


# ---- ApiChat ----

def test_api_chat_sends_the_model_the_messages_and_the_tools():
    client = FakeClient([sdk_response(sdk_message(content="hi"))])
    chat = ApiChat(client, model="some-model", extra_body={"thinking": {"type": "disabled"}})
    messages = [{"role": "user", "content": "hello"}]
    chat(messages, TOOLS)
    assert client.requests == [
        {
            "model": "some-model",
            "messages": messages,
            "tools": TOOLS,
            "extra_body": {"thinking": {"type": "disabled"}},
        }
    ]


def test_api_chat_returns_a_dict_and_remembers_the_cost_of_every_call():
    client = FakeClient(
        [
            sdk_response(sdk_message(calls=[("call_1", "query", '{"sql": "SELECT 1"}')]), 120, 15),
            sdk_response(sdk_message(content="done"), 200, 5),
        ]
    )
    chat = ApiChat(client, model="some-model")
    first = chat([{"role": "user", "content": "hello"}], TOOLS)
    chat([{"role": "user", "content": "hello"}], TOOLS)
    assert first["tool_calls"][0]["function"]["name"] == "query"
    assert [call["prompt_tokens"] for call in chat.calls] == [120, 200]
    assert [call["completion_tokens"] for call in chat.calls] == [15, 5]
    assert all(call["seconds"] >= 0 for call in chat.calls)


def test_api_chat_plays_a_whole_episode(task):
    client = FakeClient(
        [
            sdk_response(sdk_message(calls=[("call_1", "describe", '{"table": "singer"}')])),
            sdk_response(sdk_message(calls=[("call_2", "answer", json.dumps({"sql": GOLD_SQL}))])),
        ]
    )
    chat = ApiChat(client, model="some-model")
    record = run_llm_episode(DBEnv(), task, chat)
    assert record["reward"] == 1.0
    assert record["turns"] == 2
    assert len(chat.calls) == 2
    # the second request carried the first reply and its tool result back to the model
    assert [message["role"] for message in client.requests[1]["messages"]] == ["system", "user", "assistant", "tool"]


def test_two_chats_keep_separate_call_lists():
    first = ApiChat(FakeClient([sdk_response(sdk_message(content="a"))]), model="m")
    second = ApiChat(FakeClient([]), model="m")
    first([{"role": "user", "content": "x"}], TOOLS)
    assert len(first.calls) == 1
    assert second.calls == []
