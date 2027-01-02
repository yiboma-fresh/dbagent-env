import sys

from dbenv.scoring import score
from dbenv.tasks import load_tasks
from eval.records import load_records


def final_sql(record: dict) -> str | None:
    """Return the submitted SQL, or None if the model never called answer."""
    history = record["history"]
    if not history or history[-1]["action"] != "answer":
        return None
    return history[-1]["arguments"]["sql"]


def rescore(records: list[dict], tasks: dict) -> dict:
    """Score saved episodes again. No model is called."""
    strict = 0
    gained = []
    for record in records:
        sql = final_sql(record)
        if sql is None:
            continue
        task = tasks[record["task_id"]]
        if score(task.db_path, sql, task.gold_sql):
            strict += 1
        elif score(task.db_path, sql, task.gold_sql, any_columns=True):
            gained.append(record["task_id"])
    return {"episodes": len(records), "strict": strict, "any_columns": strict + len(gained), "gained": gained}


if __name__ == "__main__":
    tasks = {t.task_id: t for t in load_tasks("data/spider/dev.json", "data/spider/database", prefix="dev")}
    for path in sys.argv[1:]:
        print(path, rescore(load_records(path), tasks))
