import time
from collections import Counter
from dbenv.tasks import load_tasks
from dbenv.db import run_sql
from dbenv.scoring import score

tasks = load_tasks("data/spider/dev.json", "data/spider/database", prefix="dev")

ok = 0
rejected = []
errors = []
not_true = []
empty_by_db = Counter()
slowest_seconds = -1.0
slowest_task = None
for task in tasks:
    start = time.monotonic()
    try:
        rows = run_sql(task.db_path, task.gold_sql)
    except ValueError as e:
        rejected.append((task,e))
        continue      
    except Exception as e:
        errors.append((task,e))
        continue       
    seconds = time.monotonic() - start
    ok += 1
    if not rows:
        empty_by_db[task.db_id] += 1
    if seconds > slowest_seconds:
        slowest_seconds = seconds
        slowest_task = task    

    if score(task.db_path, task.gold_sql, task.gold_sql) is not True:
        not_true.append(task)      

print(f"Total: {len(tasks)}, OK: {ok}, Rejected: {len(rejected)}, Errors: {len(errors)}, self-score not True: {len(not_true)}")
print(f"Empty results: {sum(empty_by_db.values())}/{len(tasks)}")
for db_id, count in empty_by_db.most_common():
    print(f"  {db_id}: {count}")

if slowest_task is not None:
    print(
        f"Slowest: {slowest_task.task_id} ({slowest_task.db_id}) "
        f"took {slowest_seconds:.4f}s"
    )
    print(f"  SQL: {slowest_task.gold_sql}")

if rejected:
    print("\n--- Rejected by check_select ---")
    for task, e in rejected:
        print(f"[{task.task_id}] ({task.db_id}) {e}")
        print(f"  SQL: {task.gold_sql}")

if errors:
    print("\n--- Other errors ---")
    for task, e in errors:
        print(f"[{task.task_id}] ({task.db_id}) {type(e).__name__}: {e}")
        print(f"  SQL: {task.gold_sql}")

if not_true:
    print("\n--- Self-score not True ---")
    for task in not_true:
        print(f"[{task.task_id}] ({task.db_id})")
        print(f"  SQL: {task.gold_sql}")