import random
from agents.policies import run_episode, oracle_policy, random_policy
from dbenv.tasks import load_tasks, shuffled
from dbenv.core import DBEnv

tasks = load_tasks("data/spider/dev.json", "data/spider/database", prefix="dev")
smoke = shuffled(tasks, seed=0)[:50]

env = DBEnv()               # 全程只用这一个环境对象
rng = random.Random(0)

oracle_records = [run_episode(env, task, oracle_policy, rng) for task in tasks]
random_records = [run_episode(env, task, random_policy, rng) for task in smoke]

#冒烟集前 5 个 task_id
print("1. Smoke first 5:", [task.task_id for task in smoke[:5]])

#2. oracle 在 1,034 题上成功了几题；不是全对则列出失败的 task_id
oracle_ok = sum(r["reward"] == 1.0 for r in oracle_records)
oracle_failed = [r["task_id"] for r in oracle_records if r["reward"] != 1.0]
print(f"2. Oracle solved: {oracle_ok}/{len(oracle_records)}")
if oracle_failed:
    print("   Oracle failed:", oracle_failed)

# 3. random 在冒烟集 50 题上成功了几题，是哪几题
random_solved_ids = [r["task_id"] for r in random_records if r["reward"] == 1.0]
print(f"3. Random solved: {len(random_solved_ids)}/{len(random_records)}", random_solved_ids)

# 4. random 的平均步数
random_avg_steps = sum(r["steps"] for r in random_records) / len(random_records)
print(f"4. Random avg steps: {random_avg_steps:.2f}")

# 5. random 有几局是步数用完结束的
random_hit_limit = sum(
    "Step limit reached" in r["history"][-1]["observation"]
    for r in random_records
)
print(f"5. Random hit step limit: {random_hit_limit}/{len(random_records)}")