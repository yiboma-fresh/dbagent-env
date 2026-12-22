import os
import sys

from openai import OpenAI

from agents.client import ApiChat
from agents.loop import run_llm_episode
from dbenv.core import DBEnv
from dbenv.tasks import load_tasks, shuffled
from eval.records import save_records, summarize

MODEL = "deepseek-flash"
OUT_PATH = f"runs/smoke-{MODEL}.jsonl"

# 命令行上跟的数字是要跑几题，不写就跑 3 题
count = int(sys.argv[1]) if len(sys.argv) > 1 else 3
tasks = load_tasks("data/spider/dev.json", "data/spider/database", prefix="dev")
smoke = shuffled(tasks, seed=0)[:50][:count]

client = OpenAI(base_url="https://api.deepseek.com", api_key=os.environ["DEEPSEEK_API_KEY"])
chat = ApiChat(client, model=MODEL, extra_body={"thinking": {"type": "disabled"}})
env = DBEnv()

records = []
for task in smoke:
    first_call = len(chat.calls)            # 这一局开始前，chat 已经被调用过几次
    record = run_llm_episode(env, task, chat)
    calls = chat.calls[first_call:]         # 属于这一局的那几次调用
    record.update(
        {
            "model": MODEL,
            "question": task.question,
            "gold_sql": task.gold_sql,
            "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
            "completion_tokens": sum(c["completion_tokens"] for c in calls),
            "seconds": sum(c["seconds"] for c in calls),
        }
    )
    records.append(record)
    save_records(records, OUT_PATH)         # 每局都存一次，中途断了也不丢
    print(task.task_id, record["reward"], record["steps"], record["stop_reason"], record["prompt_tokens"])

print(summarize(records))
