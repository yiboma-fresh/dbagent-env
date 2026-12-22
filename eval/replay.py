import sys

from eval.records import format_episode, load_records

path, task_id = sys.argv[1], sys.argv[2]
for record in load_records(path):
    if record["task_id"] == task_id:
        print(format_episode(record))
