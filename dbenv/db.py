import sqlite3
import time
from pathlib import Path


def check_select(sql: str) -> str:
    """Return the cleaned SQL if it is a single SELECT statement, else raise ValueError."""
    # 1. 去掉首尾空白和结尾的分号
    cleaned = sql.strip().rstrip(";").strip()
    # 2. 中间还有分号，说明不止一条语句
    if ";" in cleaned:                                 
        raise ValueError("only one statement is allowed")
    # 3. 取第一个单词，转成小写；空字符串没有单词
    words = cleaned.split()
    first_word = words[0].lower() if words else ""
    # 4. 第一个单词既不是 select 也不是 with，就拒绝
    if first_word not in ("select","with"):                                  
        raise ValueError("only SELECT statements are allowed")
    return cleaned

def decode_text(data: bytes) -> str:
    """Turn the bytes SQLite stored into text."""
    return data.decode("utf-8", errors="replace")        


def connect_readonly(db_path: str | Path) -> sqlite3.Connection:
    """Open a SQLite file in read-only mode."""
    if not Path(db_path).exists():
        raise FileNotFoundError(db_path)
    # 把路径变成 file:///D:/... 的形式，结尾的 ?mode=ro 表示只读
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    # SQLite 每读到一段文本，就交给 decode_text 转成 str
    conn.text_factory = decode_text
    return conn


def list_tables(db_path: str | Path) -> list[str]:
    """Return the names of all tables in the database, sorted by name."""
    conn = connect_readonly(db_path)
    try:
        rows = conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
    finally:
        conn.close()
    return [row[0] for row in rows]                                          


def table_columns(db_path: str | Path, table: str) -> list[tuple[str, str, int]]:
    """Return (name, type, pk) for every column. `table` must be a real table name."""
    conn = connect_readonly(db_path)
    try:
        rows = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
    finally:
        conn.close()
    # 每一行是 (cid, name, type, notnull, dflt_value, pk)
    return [(row[1], row[2], row[5]) for row in rows]


def table_foreign_keys(db_path: str | Path, table: str) -> list[tuple[str, str, str]]:
    """Return (column, other_table, other_column) for every foreign key. `table` must be a real table name."""
    conn = connect_readonly(db_path)
    try:
        rows = conn.execute(f'PRAGMA foreign_key_list("{table}")').fetchall()
    finally:
        conn.close()
    # 每一行是 (id, seq, table, from, to, on_update, on_delete, match)
    return [(row[3], row[2], row[4]) for row in rows]

def run_sql(db_path: str | Path, sql: str, timeout_s: float = 5.0) -> list[tuple]:
    """Run one SELECT statement on a SQLite file and return all rows."""
    cleaned = check_select(sql)
    conn = connect_readonly(db_path)
    # 截止时间 = 现在的时间 + 允许的秒数
    deadline = time.monotonic() + timeout_s                        

    def too_slow() -> bool:
        # 现在的时间已经超过截止时间了吗？
        return time.monotonic() > deadline                           

    # 让 SQLite 每执行 1000 步就调用一次 too_slow。它返回 True，查询就被打断
    conn.set_progress_handler(too_slow, 1000)
    try:
        rows = conn.execute(cleaned).fetchall()
    except sqlite3.OperationalError:
        # 被打断和 SQL 本身有错，SQLite 抛的都是 OperationalError，这里把两者分开
        if too_slow():
            raise TimeoutError(f"SQL query timed out after {timeout_s}s")                   
        raise                                  # 不是超时，原样抛出
    finally:
        conn.close()
    return rows