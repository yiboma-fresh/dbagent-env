import json

from dbenv.core import DBEnv
from dbenv.tasks import Task

SYSTEM_PROMPT = """You answer questions about a SQLite database by calling tools.

How to work:
- Call describe or sample to look at tables, and query to try out SQL.
- When you are confident, call answer with one final SELECT statement. That ends the task.
- You can make at most {max_steps} tool calls in total, so do not waste them.
- The database is read-only. Only single SELECT statements are allowed."""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "describe",
            "description": "Show the columns, types, primary key and foreign keys of one table.",
            "parameters": {
                "type": "object",
                "properties": {
                    "table": {"type": "string", "description": "Name of the table."},
                },
                "required": ["table"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sample",
            "description": "Show the first n rows of one table. n is kept between 1 and 5.",
            "parameters": {
                "type": "object",
                "properties": {
                    "table": {"type": "string", "description": "Name of the table."},
                    "n": {"type": "integer", "description": "Number of rows to show (1 to 5)."},
                },
                "required": ["table"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query",
            "description": "Run a read-only query and return the first rows, or the error message.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {"type": "string", "description": "A single read-only SELECT statement."},
                },
                "required": ["sql"],
            },
        },
    },
    {
            "type": "function",
            "function": {
                "name": "answer",
                "description": "Submit the final SQL. This always ends the episode.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "sql": {"type": "string", "description": "The final SELECT statement that answers the question."},
                    },
                    "required": ["sql"],
                },
            },
        },
]


def execute_tool_call(env: DBEnv, tool_call: dict) -> str:
    """Run one tool call from the model on the environment and return the observation."""
    name = tool_call["function"]["name"]                                          
    arguments = json.loads(tool_call["function"]["arguments"])
    return getattr(env, name)(**arguments)


def run_llm_episode(env: DBEnv, task: Task, chat) -> dict:
    """Play one episode. chat(messages, tools) returns the model's next message as a dict."""
    observation = env.reset(task)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(max_steps=env.max_steps)},
        {"role": "user", "content": observation},                   
    ]
    while not env.done:
        message = chat(messages, TOOLS)
        messages.append(message)
        tool_calls = message.get("tool_calls") or []
        if not tool_calls:
            break
        for tool_call in tool_calls:
            observation = execute_tool_call(env, tool_call)
            messages.append({"role": "tool", "tool_call_id": tool_call["id"], "content": observation})                            
            if env.done:                                         
                break
    if not env.done:
        stop_reason = "no_tool_call"
    elif env.history[-1]["action"] == "answer":
        stop_reason = "answered"
    else:
        stop_reason = "step_limit"
    return {
        "task_id": task.task_id,
        "reward": env.reward,
        "steps": env.step_count,
        "stop_reason": stop_reason,
        "history": env.history,
        "messages": messages,
    }
