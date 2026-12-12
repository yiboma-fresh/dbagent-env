from collections import Counter


def same_result(rows_a: list[tuple], rows_b: list[tuple], ordered: bool = False) -> bool:
    """Return True if two query results are the same."""
    if ordered:
        return rows_a == rows_b
    return Counter(rows_a) == Counter(rows_b)
