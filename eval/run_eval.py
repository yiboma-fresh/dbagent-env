import argparse
import json
import os
from datetime import date
from pathlib import Path

from openai import OpenAI

from agents.client import ApiChat
from agents.loop import SYSTEM_PROMPT, run_llm_episode
from dbenv.core import DBEnv
from dbenv.tasks import load_tasks, select_by_ids
from eval.records import success_interval, summarize
from eval.runner import check_config, run_all

MODELS = {
    "deepseek-flash": {
        "base_url": "https://api.deepseek.com",
        "key_env": "DEEPSEEK_API_KEY",
        "extra_body": {"thinking": {"type": "disabled"}},
    },
    "qwen3.8-flash": {
        "base_url_env": "DASHSCOPE_BASE_URL",
        "key_env": "DASHSCOPE_API_KEY",
        "extra_body": {"enable_thinking": False},
    },
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=["smoke", "eval"], default="smoke")
    parser.add_argument("--model", choices=list(MODELS), default="deepseek-flash")
    parser.add_argument("--limit", type=int, default=None, help="only the first N tasks")
    parser.add_argument("--out", default=None, help="where to write the records")
    args = parser.parse_args()
    out = Path(args.out or f"runs/{args.set}-{args.model}.jsonl")

    ids = json.loads(Path(f"data/{args.set}_ids.json").read_text(encoding="utf-8"))
    all_tasks = load_tasks("data/spider/dev.json", "data/spider/database", prefix="dev")
    tasks = select_by_ids(all_tasks, ids)[: args.limit]

    settings = MODELS[args.model]
    env = DBEnv()
    config = {
        "set": args.set,
        "model": args.model,
        "extra_body": settings["extra_body"],
        "max_steps": env.max_steps,
        "timeout_s": env.timeout_s,
        "max_chars": env.max_chars,
        "system_prompt": SYSTEM_PROMPT,
    }
    check_config(config, out)

    base_url = settings.get("base_url") or os.environ[settings["base_url_env"]]
    client = OpenAI(base_url=base_url, api_key=os.environ[settings["key_env"]])
    chat = ApiChat(client, model=args.model, extra_body=settings["extra_body"])

    def run_one(task):
        first_call = len(chat.calls)
        record = run_llm_episode(env, task, chat)
        calls = chat.calls[first_call:]
        record.update(
            {
                "model": args.model,
                "question": task.question,
                "gold_sql": task.gold_sql,
                "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
                "completion_tokens": sum(c["completion_tokens"] for c in calls),
                "seconds": sum(c["seconds"] for c in calls),
            }
        )
        print(task.task_id, record["reward"], record["steps"], record["stop_reason"], flush=True)
        return record

    records = run_all(tasks, run_one, out)
    successes = sum(record["reward"] == 1 for record in records)
    metrics = {
        "date": date.today().isoformat(),
        "set": args.set,
        "model": args.model,
        **summarize(records),
        "success_ci95": success_interval(successes, len(records)),
    }
    out.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()