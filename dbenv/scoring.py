import sqlite3
from collections import Counter
from pathlib import Path

from dbenv.db import run_sql


def same_result(rows_a: list[tuple], rows_b: list[tuple], ordered: bool = False) -> bool:
    """Return True if two query results are the same."""
    if ordered:
        return rows_a == rows_b
    return Counter(rows_a) == Counter(rows_b)


def has_order_by(sql: str) -> bool:
    """Return True if the SQL text contains ORDER BY."""
    # 先转小写，再把连续的空格和换行都压成一个空格
    normalized = " ".join(sql.lower().split())
    return "order by" in normalized                                       


def score(db_path: str | Path, pred_sql: str, gold_sql: str, timeout_s: float = 5.0) -> bool:
    """Return True if pred_sql gives the same result as gold_sql on this database."""
    gold_rows = run_sql(db_path, gold_sql, timeout_s=timeout_s)                                       
    try:
        pred_rows = run_sql(db_path, pred_sql, timeout_s=timeout_s)
    except (ValueError, sqlite3.Error, TimeoutError):
        return False                                       
    return same_result(pred_rows, gold_rows, ordered=has_order_by(gold_sql))   