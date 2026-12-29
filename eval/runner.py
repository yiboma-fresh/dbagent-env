import json
from pathlib import Path

from eval.records import load_records


def append_record(record: dict, path: str | Path) -> None:
    """Add one record to the end of a JSONL file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")   


def run_all(tasks, run_one, path: str | Path) -> list[dict]:
    """Play every task that is not in the file yet. Save each record as soon as it is finished."""
    records = load_records(path) if Path(path).exists() else []  
    finished = {record["task_id"] for record in records} 
    for task in tasks:
        if task.task_id in finished:
            continue
        record = run_one(task)   
        append_record(record, path)
        records.append(record)      
    return records


def check_config(config: dict, path: str | Path) -> None:
    """Write the settings next to the records, or refuse to mix different settings."""
    config_path = Path(path).with_suffix(".config.json")
    if config_path.exists():
        saved = json.loads(config_path.read_text(encoding="utf-8"))
        different = [k for k in sorted(set(config) | set(saved)) if k not in saved or k not in config or saved[k] != config[k]]  
        if different:
            raise ValueError(f"{path} was made with other settings: {different}")
        return
    if Path(path).exists():
        raise ValueError(f"{path} exists without {config_path}")
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
