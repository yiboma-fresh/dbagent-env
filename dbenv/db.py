import sqlite3
from pathlib import Path


def run_sql(db_path: str | Path, sql: str) -> list[tuple]:
    """Run one SQL statement on a SQLite file and return all rows."""
    # 文件不存在就报错。否则 sqlite3.connect 会悄悄新建一个空库
    if not Path(db_path).exists():
        raise FileNotFoundError(db_path)                          # 填空 1
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(sql).fetchall()                         # 填空 2
    finally:
        conn.close()                        # 不管是否出错，都关闭连接
    return rows
