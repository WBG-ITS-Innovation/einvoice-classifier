from einvoice.normalize import CANONICAL, get_normalization
from labeling.keys import key_corpus
from labeling.normalize import LABELING


def test_the_labelling_key_is_the_runtime_canonical_form():
    assert LABELING is CANONICAL
    assert get_normalization(LABELING.name) is LABELING


def test_a_key_is_the_canonical_form_of_its_raw_rows():
    raw = "Arroz Selecto 25LBS"
    (item,) = key_corpus([raw])
    assert item.key == CANONICAL.apply(raw)


def test_a_letterless_line_normalizes_to_nothing():
    assert LABELING.apply("4-10000012345 0.15") == ""
