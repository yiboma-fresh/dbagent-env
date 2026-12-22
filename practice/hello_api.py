import os

from openai import OpenAI

from agents.loop import TOOLS

client = OpenAI(base_url="https://api.deepseek.com", api_key=os.environ["DEEPSEEK_API_KEY"])
response = client.chat.completions.create(
    model="deepseek-flash",
    messages=[
        {"role": "system", "content": "You answer questions about a SQLite database by calling tools."},
        {"role": "user", "content": "Question: How many singers are there?\nTables: concert, singer"},
    ],
    tools=TOOLS,
    extra_body={"thinking": {"type": "disabled"}},
)
message = response.choices[0].message
print("content:", message.content)
print("tool_calls:", message.tool_calls)
print("usage:", response.usage)
