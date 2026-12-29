import json

from dbenv.core import DBEnv, steps_left_line
from dbenv.tasks import Task

SYSTEM_PROMPT = """You answer questions about a SQLite database by calling tools.

How to work:
- Call describe or sample to look at tables, and query to try out SQL.
- When you are confident, call answer with one final SELECT statement. That ends the task.
- You can make at most {max_steps} tool calls in total, so do not waste them.
- The database is read-only. Only single SELECT statements are allowed.
- The final answer must return exactly the columns the question asks for, in that order. Do not add extra columns such as a count you only used for sorting.
- Do not add a LIMIT or a filter that the question does not ask for.
- Every tool result ends with the number of steps left. Leave the last step for answer."""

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


JSON_TYPES = {"string": str, "integer": int}


def parse_tool_call(tool_call: dict) -> tuple[str, dict]:
    """Return (name, arguments) if the call fits one of TOOLS. Raise ValueError that says what is wrong."""
    # 工具名 -> 它的参数说明。例如 schemas["describe"]["required"] 是 ["table"]
    schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in TOOLS}
    name = tool_call["function"]["name"]
    if name not in schemas:                                                
        raise ValueError(f"unknown tool {name!r}. Tools: {', '.join(schemas)}")
    try:
        arguments = json.loads(tool_call["function"]["arguments"])
    except (json.JSONDecodeError, TypeError):
        raise ValueError("arguments are not valid JSON")
    if not isinstance(arguments, dict):                                                 
        raise ValueError("arguments must be a JSON object")
    schema = schemas[name]
    for key in schema["required"]:
        if key not in arguments:                                             
            raise ValueError(f"missing argument {key!r} for {name}")
    for key, value in arguments.items():
        if key not in schema["properties"]:                                             
            raise ValueError(f"unknown argument {key!r} for {name}")
        type_name = schema["properties"][key]["type"]
        if isinstance(value, bool) or not isinstance(value, JSON_TYPES[type_name]):                                           
            raise ValueError(f"argument {key!r} of {name} must be of type {type_name}")
    return name, arguments


def execute_tool_call(env: DBEnv, tool_call: dict) -> str:
    """Run one tool call from the model on the environment and return the observation."""
    try:
        name, arguments = parse_tool_call(tool_call)                              
    except ValueError as e:
        return f"Format error: {e}" + "\n" + steps_left_line(env.max_steps - env.step_count)                                  
    return getattr(env, name)(**arguments)


def run_llm_episode(env: DBEnv, task: Task, chat) -> dict:
    """Play one episode. chat(messages, tools) returns the model's next message as a dict."""
    observation = env.reset(task)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(max_steps=env.max_steps)},
        {"role": "user", "content": observation},                   
    ]
    turns = 0
    while not env.done and turns < env.max_steps:
        message = chat(messages, TOOLS)
        turns += 1
        messages.append(message)
        tool_calls = message.get("tool_calls") or []
        if not tool_calls:
            break
        for tool_call in tool_calls:
            observation = execute_tool_call(env, tool_call)
            messages.append({"role": "tool", "tool_call_id": tool_call["id"], "content": observation})                            
            if env.done:                                         
                break

    if env.done and env.history[-1]["action"] == "answer":
        stop_reason = "answered"
    elif env.done:
        stop_reason = "step_limit"
    elif messages[-1]["role"] == "assistant":                                              
        stop_reason = "no_tool_call"
    else:
        stop_reason = "turn_limit"
    tool_messages = [message for message in messages if message["role"] == "tool"]

    return {
        "task_id": task.task_id,
        "reward": env.reward,
        "steps": env.step_count,
        "stop_reason": stop_reason,
        "history": env.history,
        "messages": messages,
        "turns": turns,
        "format_errors": len(tool_messages) - env.step_count,
    }
