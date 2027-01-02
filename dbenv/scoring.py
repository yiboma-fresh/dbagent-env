import sqlite3
from collections import Counter
from pathlib import Path
from itertools import permutations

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


def score(db_path: str | Path, pred_sql: str, gold_sql: str, timeout_s: float = 5.0, any_columns: bool = False) -> bool:
    """Return True if pred_sql gives the same result as gold_sql on this database."""
    gold_rows = run_sql(db_path, gold_sql, timeout_s=timeout_s)                                       
    try:
        pred_rows = run_sql(db_path, pred_sql, timeout_s=timeout_s)
    except (ValueError, sqlite3.Error, TimeoutError):
        return False                                       
    return same_result_any_columns(pred_rows, gold_rows, ordered=has_order_by(gold_sql)) if any_columns else same_result(pred_rows, gold_rows, ordered=has_order_by(gold_sql))   

def same_result_any_columns(rows_a: list[tuple], rows_b: list[tuple], ordered: bool = False) -> bool:
    """Like same_result, but the columns may come in a different order."""
    if same_result(rows_a, rows_b, ordered=ordered):            
        return True
    if len(rows_a) != len(rows_b) or len(rows_a[0]) != len(rows_b[0]):             
        return False
    width = len(rows_b[0])
    if width > 6:        # 7 列有 5040 种排列，太慢
        return False
    for order in permutations(range(width)):
        moved = [tuple(row[i] for i in order) for row in rows_b]    
        if same_result(rows_a, moved, ordered=ordered):         
            return True
    return False