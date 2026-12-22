import time


def message_to_dict(message) -> dict:
    """Turn the SDK's message object into a plain dict that can be saved and sent back to the API."""
    result = {"role": "assistant", "content": message.content}             
    if message.tool_calls:
        result["tool_calls"] = [
            {
                "id": tool_call.id,                                     
                "type": "function",
                "function": {"name": tool_call.function.name, "arguments": tool_call.function.arguments},   
            }
            for tool_call in message.tool_calls
        ]
    return result


class ApiChat:
    """A real model behind an OpenAI-compatible API. Use it like a function: chat(messages, tools)."""

    def __init__(self, client, model: str, extra_body: dict | None = None):
        self.client = client
        self.model = model
        self.extra_body = extra_body
        self.calls = []          # 每次调用记一条：用了多少 token、花了几秒

    def __call__(self, messages: list[dict], tools: list[dict]) -> dict:
        start = time.monotonic()
        response = self.client.chat.completions.create(
            model=self.model, messages=messages, tools=tools, extra_body=self.extra_body
        )
        seconds = time.monotonic() - start                                          
        self.calls.append(
            {
                "prompt_tokens": response.usage.prompt_tokens,                           
                "completion_tokens": response.usage.completion_tokens,                      
                "seconds": seconds,
            }
        )
        return message_to_dict(response.choices[0].message)
