import json
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Task:
    """One question from Spider."""

    task_id: str
    db_id: str
    question: str
    gold_sql: str
    db_path: Path


def load_tasks(json_path: str | Path, db_root: str | Path, prefix: str) -> list[Task]:
    """Read a Spider question file and return one Task per question."""
    with open(json_path, encoding="utf-8") as f:
        items = json.load(f)
    tasks = []
    for i, item in enumerate(items):
        db_id = item["db_id"]
        task = Task(
            task_id=f"{prefix}-{i}",                  
            db_id=db_id,
            question=item["question"],                 
            gold_sql=item["query"],                 
            db_path=Path(db_root)/ db_id / f"{db_id}.sqlite",                
        )
        tasks.append(task)
    return tasks


def shuffled(tasks: list[Task], seed: int) -> list[Task]:
    """Return a shuffled copy of tasks. The same seed always gives the same order."""
    rng = random.Random(seed)
    result = list(tasks)                     
    rng.shuffle(result)
    return result

def normalize_sql(sql: str) -> str:
    """Lowercase, squeeze spaces, drop a final semicolon."""
    return " ".join(sql.lower().split()).rstrip("; ")   


def pick_eval(ordered: list[Task], skip: int, count: int, is_usable) -> list[Task]:
    """Skip the first tasks, then keep count usable tasks, one per gold SQL."""
    seen = {(task.db_id, normalize_sql(task.gold_sql)) for task in ordered[:skip]}
    picked = []
    for task in ordered[skip:]:
        key = (task.db_id, normalize_sql(task.gold_sql))
        if key in seen or not is_usable(task):         
            continue
        seen.add(key)             
        picked.append(task)
        if len(picked) == count:
            return picked
    raise ValueError(f"needed {count} usable tasks, only found {len(picked)} (short by {count - len(picked)})")               


def select_by_ids(tasks: list[Task], ids: list[str]) -> list[Task]:
    """Return the tasks with these ids, in the order of ids."""
    by_id = {task.task_id: task for task in tasks}         
    missing = [id for id in ids if id not in by_id]       
    if missing:
        raise ValueError(f"unknown task ids: {missing}")
    return [by_id[id] for id in ids]