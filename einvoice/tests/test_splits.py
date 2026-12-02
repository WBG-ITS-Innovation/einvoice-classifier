import pytest

from einvoice.corpus import LabeledExample
from einvoice.splits import SplitError, split_by_group


def _grouped(groups: int, per_group: int = 3) -> list[LabeledExample]:
    return [
        LabeledExample(
            description=f"articulo {g} variante {v}",
            category="alimentos" if g % 2 else "bebidas",
            group=str(g),
        )
        for g in range(groups)
        for v in range(per_group)
    ]


def _side(parts, example):
    return next(name for name, rows in parts.items() if example in rows)


def test_a_split_by_group_never_puts_one_group_on_two_sides():
    examples = _grouped(60)

    parts = split_by_group(examples, fractions={"calibration": 0.1, "holdout": 0.1}, seed=0)

    assert parts["calibration"] and parts["holdout"] and parts["remainder"]
    sides: dict[str, set[str]] = {}
    for example in examples:
        sides.setdefault(example.group, set()).add(_side(parts, example))
    assert all(len(names) == 1 for names in sides.values())
    assert sum(len(rows) for rows in parts.values()) == len(examples)


def test_a_group_whose_rows_carry_two_categories_still_stays_on_one_side():
    examples = _grouped(60) + [
        LabeledExample(
            description=f"articulo {g} otra lectura",
            category="bebidas" if g % 2 else "alimentos",
            group=str(g),
        )
        for g in range(60)
    ]

    parts = split_by_group(examples, fractions={"calibration": 0.1, "holdout": 0.1}, seed=0)

    sides: dict[str, set[str]] = {}
    for example in examples:
        sides.setdefault(example.group, set()).add(_side(parts, example))
    assert parts["calibration"] and parts["holdout"]
    assert [group for group, names in sides.items() if len(names) > 1] == []


def test_a_slice_never_takes_a_categorys_last_group_even_when_its_target_asks_for_it():
    examples = [
        LabeledExample(description=f"articulo {g}", category="bebidas", group=str(g))
        for g in range(2)
    ]

    parts = split_by_group(examples, fractions={"holdout": 0.9}, seed=0)

    assert len(parts["holdout"]) == 1
    assert len(parts["remainder"]) == 1


def test_a_split_by_group_refuses_an_example_with_no_group():
    examples = [*_grouped(10), LabeledExample(description="suelto", category="bebidas")]

    with pytest.raises(SplitError, match="1 of 31 examples carry no group"):
        split_by_group(examples, fractions={"calibration": 0.1}, seed=0)
