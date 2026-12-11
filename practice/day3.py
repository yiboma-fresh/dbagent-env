import json
import sqlite3

with open("data/spider/dev.json",encoding="utf-8") as f:
    data = json.load(f)

print("total:",len(data))
print("fields:",list(data[0].keys()))


tasks = [item for item in data if item["db_id"] == "concert_singer"]

print("concert_singer tasks: ", len(tasks))

for i,item in enumerate(tasks[:],start = 1):
    print(i,item["question"])

conn = sqlite3.connect("data/spider/database/concert_singer/concert_singer.sqlite")
tables = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
print("tables:",tables)

show_schema = True
if show_schema:
    for t in tables:
        name = t[0]
        print()
        print("====", name, "====")
        for col in conn.execute(f"PRAGMA table_info({name})").fetchall():
            print("  column:", col[1], "| type:", col[2], "| pk:", col[5])
        for row in conn.execute(f"SELECT * FROM {name} LIMIT 3").fetchall():
            print("  sample:", row)


my_sqls = {
    1 : "SELECT COUNT(*) FROM singer",
    2 : "SELECT COUNT(*) FROM singer",
    3 : "SELECT name,country,age FROM singer ORDER BY age DESC",
    4 : "SELECT name,country,age FROM singer ORDER BY age DESC",
    5 : "SELECT AVG(age),MIN(age),MAX(age) FROM singer WHERE country = 'France'",
    6 : "SELECT AVG(age),MIN(age),MAX(age) FROM singer WHERE country = 'France'",
    7 : "SELECT song_name,song_release_year FROM singer WHERE age = (SELECT MIN(age) FROM singer)",
    8 : "SELECT song_name,song_release_year FROM singer WHERE age = (SELECT MIN(age) FROM singer)",
    9 : "SELECT DISTINCT country FROM singer WHERE age > 20",
    10 : "SELECT DISTINCT country FROM singer WHERE age > 20",
    11 : "SELECT country,count(country) FROM singer GROUP BY country",
    12 : "SELECT country,count(country) FROM singer GROUP BY country",
    13 : "SELECT song_name FROM singer WHERE age > (SELECT AVG(age) FROM singer)",
    14 : "SELECT song_name FROM singer WHERE age > (SELECT AVG(age) FROM singer)",
    15 : "SELECT location,name FROM stadium WHERE capacity BETWEEN 5000 AND 10000",
    24 : "SELECT name,COUNT(*) FROM concert JOIN stadium ON stadium.stadium_id = concert.stadium_id GROUP BY concert.stadium_id",
    38 : "SELECT name FROM singer JOIN singer_in_concert ON singer.singer_id = singer_in_concert.singer_id JOIN concert ON concert.concert_id = singer_in_concert.concert_id WHERE year = 2014"
}


print("\n====== 批改结果 =====")
bingo = 0
for n,my_sql in my_sqls.items():
    task = tasks[n - 1]
    print(f"question{n}:{task['question']}")
    mine_rows = conn.execute(my_sql).fetchall()
    gold_rows = conn.execute(task["query"]).fetchall()
    if mine_rows == gold_rows:
        print("well done")
        bingo += 1
    else:
        print("mine_rows:",mine_rows)
        print("gold_rows:",gold_rows)

print(f"正确率：{bingo * 1.0} / {len(my_sqls)}")


