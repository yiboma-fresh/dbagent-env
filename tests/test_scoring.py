from dbenv.scoring import same_result


def test_identical_results():
    assert same_result([(1, "a"), (2, "b")], [(1, "a"), (2, "b")])


def test_row_order_ignored_by_default():
    assert same_result([(1,), (2,)], [(2,), (1,)])


def test_row_order_matters_when_ordered():
    assert same_result([(1,), (2,)], [(1,), (2,)], ordered=True)
    assert not same_result([(1,), (2,)], [(2,), (1,)], ordered=True)


def test_duplicate_rows_count():
    # the DISTINCT case from day 3: 3 rows vs 2 rows
    assert not same_result([("Joe",), ("Joe",), ("Tim",)], [("Joe",), ("Tim",)])


def test_extra_column_is_different():
    assert not same_result([("Joe", 52)], [("Joe",)])


def test_empty_results():
    assert same_result([], [])
    assert not same_result([], [(1,)])


def test_rows_with_null_and_mixed_types():
    a = [(None,), (1,), ("x",)]
    b = [("x",), (None,), (1,)]
    assert same_result(a, b)


def test_text_and_number_are_different():
    assert not same_result([("1",)], [(1,)])
