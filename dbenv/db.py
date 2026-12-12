'''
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
'''

import sqlite3
from pathlib import Path


def check_select(sql: str) -> str:
    """Return the cleaned SQL if it is a single SELECT statement, else raise ValueError."""
    # 1. 去掉首尾空白和结尾的分号
    cleaned = sql.strip().rstrip(";").strip()
    # 2. 中间还有分号，说明不止一条语句
    if ";" in cleaned:                                   # 填空 1
        raise ValueError("only one statement is allowed")
    # 3. 取第一个单词，转成小写；空字符串没有单词
    words = cleaned.split()
    first_word = words[0].lower() if words else ""
    # 4. 第一个单词既不是 select 也不是 with，就拒绝
    if first_word not in ("select","with"):                                   # 填空 2
        raise ValueError("only SELECT statements are allowed")
    return cleaned


def connect_readonly(db_path: str | Path) -> sqlite3.Connection:
    """Open a SQLite file in read-only mode."""
    if not Path(db_path).exists():
        raise FileNotFoundError(db_path)
    # 把路径变成 file:///D:/... 的形式，结尾的 ?mode=ro 表示只读
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    return sqlite3.connect(uri, uri=True)


def run_sql(db_path: str | Path, sql: str) -> list[tuple]:
    """Run one SELECT statement on a SQLite file and return all rows."""
    cleaned = check_select(sql)                            # 填空 3：先检查语句
    conn = connect_readonly(db_path)                                # 填空 4：再用只读方式连接
    try:
        rows = conn.execute(cleaned).fetchall()
    finally:
        conn.close()
    return rows
