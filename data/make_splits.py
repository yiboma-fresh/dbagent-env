import json
from collections import Counter

from dbenv.db import run_sql
from dbenv.tasks import load_tasks, pick_eval, shuffled

BAD_DBS = {"flight_2"}   # 文本列带多余空格，80 题里 50 题标准答案是错的


def is_usable(task):
    return False if task.db_id in BAD_DBS else len(run_sql(task.db_path, task.gold_sql)) > 0


def write_ids(path, tasks):
    with open(path, "w", encoding="utf-8") as f:
        json.dump([task.task_id for task in tasks], f, indent=0)


tasks = load_tasks("data/spider/dev.json", "data/spider/database", prefix="dev")
ordered = shuffled(tasks, seed=0)
smoke = ordered[:50]
evaluation = pick_eval(ordered, skip=50, count=200, is_usable=is_usable)
write_ids("data/smoke_ids.json", smoke)
write_ids("data/eval_ids.json", evaluation)

print("eval:", len(evaluation), [t.task_id for t in evaluation[:5]], "last:", evaluation[-1].task_id)
print(Counter(t.db_id for t in evaluation).most_common())
