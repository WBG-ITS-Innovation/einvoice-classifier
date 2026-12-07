import pytest

from labeling.ports import LabellerError, LabelRequest
from labeling.tests.fakes import ScriptedLabeller, ShortAnsweringLabeller


def requests(*texts):
    return [LabelRequest(text=text) for text in texts]


def test_a_backend_answers_every_request_in_order():
    labeller = ScriptedLabeller({"arroz": "alimentos", "aceite": "aceites_y_grasas"})
    answers = labeller.label_batch(requests("arroz", "aceite"))
    assert [a.category for a in answers] == ["alimentos", "aceites_y_grasas"]


def test_a_backend_abstains_in_the_items_own_position():
    labeller = ScriptedLabeller({"arroz": "alimentos"})
    answers = labeller.label_batch(requests("arroz", "descuento", "arroz"))
    assert [a.abstained for a in answers] == [False, True, False]


def test_a_backend_raises_for_the_batch_rather_than_answering_partly():
    labeller = ScriptedLabeller({}, fail_on="boom")
    with pytest.raises(LabellerError):
        labeller.label_batch(requests("arroz", "boom"))


def test_the_short_answering_fake_really_is_short():
    labeller = ShortAnsweringLabeller(drop="skip")
    assert len(labeller.label_batch(requests("a", "skip", "b"))) == 2
