import sqlite3

from dbenv.db import list_tables, run_sql, table_columns, table_foreign_keys
from dbenv.scoring import score
from dbenv.tasks import Task

EPISODE_OVER = "The episode is over."


def format_rows(rows: list[tuple], max_rows: int = 20) -> str:
    """Turn result rows into text: one row per line, at most max_rows rows, then a count line."""
    lines = [str(row) for row in rows[:max_rows]]                       
    if len(rows) > max_rows:                                                 
        lines.append(f"({len(rows)} rows, showing the first {max_rows})")
    else:
        lines.append(f"({len(rows)} rows)")
    return "\n".join(lines)

TRUNCATED = "\n... (truncated)"


def truncate(text: str, max_chars: int = 1500) -> str:
    """Cut text that is too long and say so at the end. The result is never longer than max_chars."""
    if len(text) <= max_chars:                                               
        return text
    return text[:max_chars - len(TRUNCATED)] + TRUNCATED                          


def steps_left_line(steps_left: int) -> str:
    """The last line of every tool result while the episode goes on."""
    return "[steps left: 1 - call answer now]" if steps_left == 1 else f"[steps left: {steps_left}]"  

class DBEnv:
    """One episode is one question: explore the database with query, then submit with answer."""

    def __init__(self, max_steps: int = 10, timeout_s: float = 5.0, max_chars: int = 1500):
        self.max_steps = max_steps
        self.timeout_s = timeout_s
        self.task = None
        self.tables = []
        self.step_count = 0
        self.done = False
        self.reward = 0.0
        self.history = []
        self.max_chars = max_chars

    def reset(self, task: Task) -> str:
        """Start a new episode on this task and return the first observation."""
        self.task = task
        self.tables = list_tables(self.task.db_path)                               
        self.step_count = 0
        self.done = False
        self.reward = 0.0
        self.history = []
        return f"Question: {task.question}\nTables: {', '.join(self.tables)}"


    def _find_table(self, table: str) -> str | None:
        """Return the real name of the table (upper/lower case is ignored), or None."""
        for name in self.tables:
            if name.lower() == table.lower():                                       
                return name
        return None


    def _no_such_table(self, table: str) -> str:
        return f"Error: no such table: {table}. Tables: {', '.join(self.tables)}"


    def describe(self, table: str) -> str:
        """Show the columns, types, primary key and foreign keys of one table."""
        if self.task is None:
            raise RuntimeError("call reset() before describe()")
        if self.done:
            return EPISODE_OVER
        name = self._find_table(table)                                     
        if name is None:
            observation = self._no_such_table(table)
        else:
            lines = [f"Table: {name}", "Columns:"]
            for column, column_type, pk in table_columns(self.task.db_path, name):
                extra = ", primary key" if pk != 0 else ""                             
                lines.append(f"  {column} ({column_type}{extra})")
            foreign_keys = table_foreign_keys(self.task.db_path, name)
            if foreign_keys:
                lines.append("Foreign keys:")
                for column, other_table, other_column in foreign_keys:
                    lines.append(f"  {column} -> {other_table}.{other_column}")
            observation = "\n".join(lines)
        return self._finish_step("describe", {"table": table}, observation)


    def sample(self, table: str, n: int = 3) -> str:
        """Show the first n rows of one table. n is kept between 1 and 5."""
        if self.task is None:
            raise RuntimeError("call reset() before sample()")
        if self.done:
            return EPISODE_OVER
        name = self._find_table(table)
        if name is None:
            observation = self._no_such_table(table)
        else:
            limit = max(1, min(n, 5))                               
            rows = run_sql(self.task.db_path, f'SELECT * FROM "{name}" LIMIT {limit}', timeout_s=self.timeout_s)    
            columns = [column for column, column_type, pk in table_columns(self.task.db_path, name)]
            observation = "Columns: " + ", ".join(columns) + "\n" + format_rows(rows)
        return self._finish_step("sample", {"table": table, "n": n}, observation)


    def query(self, sql: str) -> str:
        """Run a read-only query and return the first rows, or the error message."""
        if self.task is None:
            raise RuntimeError("call reset() before query()")
        if self.done:
            return EPISODE_OVER
        try:
            rows = run_sql(self.task.db_path,sql,timeout_s = self.timeout_s)
            observation = format_rows(rows)
        except (ValueError, sqlite3.Error, TimeoutError) as e:
            observation = f"Error: {e}"
        return self._finish_step("query", {"sql":sql}, observation)


    def answer(self, sql: str) -> str:
        """Submit the final SQL. This always ends the episode."""
        if self.task is None:
            raise RuntimeError("call reset() before answer()")
        if self.done:
            return EPISODE_OVER
        correct = score(self.task.db_path,sql,self.task.gold_sql,timeout_s = self.timeout_s)
        self.reward = 1.0 if correct else 0.0
        self.done = True                                   
        return self._finish_step("answer", {"sql":sql}, "Answer submitted. " + EPISODE_OVER)


    def _finish_step(self, action: str, arguments: dict, observation: str) -> str:
        """Count the step, end the episode if the step limit is reached, and record the step."""
        self.step_count += 1
        observation = truncate(observation, self.max_chars)
        steps_left = self.max_steps - self.step_count
        if not self.done and steps_left <= 0:
            self.done = True
            observation = observation + "\nStep limit reached. " + EPISODE_OVER
        elif not self.done:                                           
            observation = observation + "\n" + steps_left_line(steps_left)          
        self.history.append({"action": action, "arguments": arguments, "observation": observation})
        return observation
