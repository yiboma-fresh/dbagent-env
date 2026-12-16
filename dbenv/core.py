import sqlite3

from dbenv.db import list_tables, run_sql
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


class DBEnv:
    """One episode is one question: explore the database with query, then submit with answer."""

    def __init__(self, max_steps: int = 10, timeout_s: float = 5.0):
        self.max_steps = max_steps
        self.timeout_s = timeout_s
        self.task = None
        self.tables = []
        self.step_count = 0
        self.done = False
        self.reward = 0.0
        self.history = []

    def reset(self, task: Task) -> str:
        """Start a new episode on this task and return the first observation."""
        self.task = task
        self.tables = list_tables(self.task.db_path)                               
        self.step_count = 0
        self.done = False
        self.reward = 0.0
        self.history = []
        return f"Question: {task.question}\nTables: {', '.join(self.tables)}"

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
        return self._finish_step("query", sql, observation)

    def answer(self, sql: str) -> str:
        """Submit the final SQL. This always ends the episode."""
        if self.task is None:
            raise RuntimeError("call reset() before answer()")
        if self.done:
            return EPISODE_OVER
        correct = score(self.task.db_path,sql,self.task.gold_sql,timeout_s = self.timeout_s)
        self.reward = 1.0 if correct else 0.0
        self.done = True                                   
        return self._finish_step("answer", sql, "Answer submitted. " + EPISODE_OVER)

    def _finish_step(self, action: str, argument: str, observation: str) -> str:
        """Count the step, end the episode if the step limit is reached, and record the step."""
        self.step_count += 1
        if not self.done and self.step_count >= self.max_steps:                                           
            self.done = True
            observation = observation + "\nStep limit reached. " + EPISODE_OVER
        self.history.append({"action": action, "argument": argument, "observation": observation})
        return observation
