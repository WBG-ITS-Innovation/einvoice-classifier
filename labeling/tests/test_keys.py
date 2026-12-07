from labeling.keys import key_corpus
from labeling.normalize import LABELING


def test_rows_collapsing_to_one_key_are_counted_together():
    rows = [
        "Arroz Selecto 25LBS",
        "arroz  selecto 10 lb",
        "ACEITE DE OLIVA 500ML",
    ]
    items = {item.key: item for item in key_corpus(rows)}
    assert items[LABELING.apply(rows[0])].raw_count == 2
    assert len(items) == 2


def test_the_representative_is_a_raw_description_not_the_key():
    (item,) = key_corpus(["ACEITE DE OLIVA 500ML"])
    assert item.representative == "ACEITE DE OLIVA 500ML"
    assert item.key != item.representative


def test_rows_that_normalize_to_nothing_get_the_empty_key():
    items = key_corpus(["4-10000012345 0.15", "30012345"])
    assert [i.key for i in items] == [""]
    assert items[0].raw_count == 2


def test_output_is_ordered_by_raw_count_descending():
    rows = ["uno"] + ["dos"] * 3 + ["tres"] * 2
    assert [i.raw_count for i in key_corpus(rows)] == [3, 2, 1]
