import random

from dbenv.core import DBEnv
from dbenv.tasks import Task

ACTIONS = ["describe", "sample", "query", "answer"]
BAD_TABLE = "no_such_table"


def oracle_policy(env: DBEnv, task: Task, rng: random.Random) -> tuple[str, dict]:
    """Cheat: submit the gold SQL. Used to check the environment, never as a baseline."""
    return "answer", {"sql": task.gold_sql}                                          


def random_policy(env: DBEnv, task: Task, rng: random.Random) -> tuple[str, dict]:
    """Pick a random action on a random table. One of the choices is a table that does not exist."""
    action = rng.choice(ACTIONS)                                           
    table = rng.choice(env.tables + [BAD_TABLE])
    if action in ("describe", "sample"):
        return action, {"table": table}                                        
    return action, {"sql": f'SELECT * FROM "{table}"'}


def run_episode(env: DBEnv, task: Task, policy, rng: random.Random) -> dict:
    """Play one episode with the policy and return a record of what happened."""
    env.reset(task)                                                   
    while not env.done:                                              
        action, arguments = policy(env, task, rng)
        getattr(env, action)(**arguments)
    return {
        "task_id": task.task_id,
        "reward": env.reward,                                    
        "steps": env.step_count,                                      
        "history": env.history,
    }
