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
