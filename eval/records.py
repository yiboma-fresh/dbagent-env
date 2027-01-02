import json
import math
from collections import Counter
from pathlib import Path


def save_records(records: list[dict], path: str | Path) -> None:
    """Write the records as JSONL: one JSON object per line."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")                                    


def load_records(path: str | Path) -> list[dict]:
    """Read a JSONL file written by save_records."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]             


def summarize(records: list[dict]) -> dict:
    """Compute the numbers we report for a run."""
    if not records:
        raise ValueError("no records to summarize")
    count = len(records)
    return {
        "episodes": count,
        "success_rate": sum(record["reward"] for record in records) / count,                                    
        "mean_steps": sum(record["steps"] for record in records) / count,                                   
        "stop_reasons": dict(Counter(record["stop_reason"] for record in records)),                    
        "format_errors": sum(record["format_errors"] for record in records),
        "prompt_tokens": sum(record.get("prompt_tokens", 0) for record in records),
        "completion_tokens": sum(record.get("completion_tokens", 0) for record in records),
    }


def format_episode(record: dict) -> str:
    """Turn one record into text a person can read: the conversation in order, then the result."""
    lines = [f"=== {record['task_id']} ==="]
    for message in record["messages"]:
        role = message["role"]
        if role == "system":
            continue
        if message.get("content"):
            lines.append(f"[{role}] {message['content']}")
        for tool_call in message.get("tool_calls") or []:
            function = tool_call["function"]
            lines.append(f"[assistant calls] {function['name']} {function['arguments']}")
    if "gold_sql" in record:
        lines.append(f"[gold] {record['gold_sql']}")
    lines.append(
        f"[result] reward {record['reward']} | steps {record['steps']} | turns {record['turns']} | {record['stop_reason']}"
    )
    return "\n".join(lines)

def success_interval(successes: int, count: int, z: float = 1.96) -> tuple[float, float]:
    """Return the 95% Wilson interval for a success rate."""
    p = successes / count
    scale = 1 + z**2 / count
    center = (p + z**2 / (2*count)) / scale   
    half = z / scale * math.sqrt(p * (1-p) / count + z**2/(4*(count**2)))    
    return max(0.0, center - half), min(1.0, center + half)

def paired_p_value(fixed: int, broken: int) -> float:
    """Exact two-sided McNemar test: could these flips be pure luck?"""
    flips = fixed + broken
    smaller = min(fixed, broken)
    one_side = sum(math.comb(flips, k) for k in range(smaller + 1))/ (2 ** flips)    
    return min(1.0, 2 * one_side)