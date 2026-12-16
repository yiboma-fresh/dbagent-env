import sqlite3

import pytest

from dbenv.db import connect_readonly, run_sql


@pytest.fixture
def db_path(tmp_path):
    """A database where one name was saved with bytes that are not valid UTF-8."""
    path = tmp_path / "toy.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE players (player_id INTEGER PRIMARY KEY, last_name TEXT);
        INSERT INTO players VALUES (1, 'Smith');
        INSERT INTO players VALUES (2, 'Müller');
        INSERT INTO players VALUES (3, '李娜');
        -- the bytes of 'Albarrac', then one byte (0xCD) that is not valid UTF-8, then 'N'
        INSERT INTO players VALUES (4, CAST(X'416C626172726163CD4E' AS TEXT));
        """
    )
    conn.commit()
    conn.close()
    return path


def test_text_that_is_not_valid_utf8_can_still_be_read(db_path):
    rows = run_sql(db_path, "SELECT last_name FROM players WHERE player_id = 4")
    assert len(rows) == 1
    name = rows[0][0]
    assert isinstance(name, str)
    assert name.startswith("Albarrac")
    assert name.endswith("N")


def test_valid_text_is_not_changed(db_path):
    rows = run_sql(db_path, "SELECT last_name FROM players WHERE player_id <= 3 ORDER BY player_id")
    assert rows == [("Smith",), ("Müller",), ("李娜",)]


def test_whole_table_can_be_read_through_the_readonly_connection(db_path):
    conn = connect_readonly(db_path)
    try:
        rows = conn.execute("SELECT * FROM players").fetchall()
    finally:
        conn.close()
    assert len(rows) == 4
