import json

import pytest

from dbenv.tasks import Task, load_tasks, shuffled

ITEMS = [
    {
        "db_id": "concert_singer",
        "question": "How many singers do we have?",
        "query": "SELECT count(*) FROM singer",
        "query_toks": ["SELECT", "count", "(", "*", ")", "FROM", "singer"],
    },
    {
        "db_id": "concert_singer",
        "question": "What is the average age of all singers?",
        "query": "SELECT avg(age) FROM singer",
    },
    {
        "db_id": "pets_1",
        "question": "How many pets are there?",
        "query": "SELECT count(*) FROM pets",
    },
]


@pytest.fixture
def spider_dir(tmp_path):
    """Build a tiny fake copy of the Spider folder: one question file, no databases."""
    (tmp_path / "dev.json").write_text(json.dumps(ITEMS), encoding="utf-8")
    return tmp_path


@pytest.fixture
def tasks(spider_dir):
    return load_tasks(spider_dir / "dev.json", spider_dir / "database", prefix="dev")


def make_tasks(n):
    """Build n simple tasks without reading any file."""
    return [Task(f"dev-{i}", "db", f"question {i}", "SELECT 1", "x.sqlite") for i in range(n)]


def test_one_task_per_question(tasks):
    assert len(tasks) == 3
    assert all(isinstance(task, Task) for task in tasks)


def test_fields_come_from_the_json(tasks):
    first = tasks[0]
    assert first.db_id == "concert_singer"
    assert first.question == "How many singers do we have?"
    assert first.gold_sql == "SELECT count(*) FROM singer"


def test_task_id_is_prefix_plus_position_in_the_file(tasks):
    assert [task.task_id for task in tasks] == ["dev-0", "dev-1", "dev-2"]


def test_db_path_follows_the_spider_layout(tasks, spider_dir):
    assert tasks[2].db_path == spider_dir / "database" / "pets_1" / "pets_1.sqlite"


def test_db_root_can_be_a_plain_string(spider_dir):
    tasks = load_tasks(str(spider_dir / "dev.json"), str(spider_dir / "database"), prefix="train")
    assert tasks[0].task_id == "train-0"
    assert tasks[0].db_path == spider_dir / "database" / "concert_singer" / "concert_singer.sqlite"


def test_missing_question_file_raises(spider_dir):
    with pytest.raises(FileNotFoundError):
        load_tasks(spider_dir / "nope.json", spider_dir / "database", prefix="dev")


def test_shuffled_same_seed_gives_same_order():
    tasks = make_tasks(20)
    assert shuffled(tasks, seed=7) == shuffled(tasks, seed=7)


def test_shuffled_changes_the_order_but_keeps_every_task():
    tasks = make_tasks(20)
    result = shuffled(tasks, seed=7)
    assert result != tasks
    assert sorted(task.task_id for task in result) == sorted(task.task_id for task in tasks)


def test_shuffled_leaves_the_input_list_alone():
    tasks = make_tasks(20)
    before = list(tasks)
    shuffled(tasks, seed=7)
    assert tasks == before


def test_different_seeds_give_different_orders():
    tasks = make_tasks(20)
    assert shuffled(tasks, seed=1) != shuffled(tasks, seed=2)
