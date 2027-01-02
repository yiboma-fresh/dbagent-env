import sys

from eval.records import load_records, paired_p_value

old = {record["task_id"]: record["reward"] for record in load_records(sys.argv[1])}
new = {record["task_id"]: record["reward"] for record in load_records(sys.argv[2])}
fixed = [task_id for task_id in old if old[task_id] == 0 and new[task_id] == 1]
broken = [task_id for task_id in old if old[task_id] == 1 and new[task_id] == 0]
still_wrong = [task_id for task_id in old if old[task_id] == 0 and new[task_id] == 0]
print("old:", sum(old.values()), "new:", sum(new.values()), "of", len(old))
print("fixed:", fixed)
print("broken:", broken)
print("still wrong:", still_wrong)
print(f"p-value: {paired_p_value(len(fixed), len(broken)):.4f}")