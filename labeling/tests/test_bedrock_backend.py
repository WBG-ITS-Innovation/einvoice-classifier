import json
from unittest.mock import MagicMock, patch

import pytest

from labeling.aws_bedrock import BedrockCallError
from labeling.backends.bedrock import BedrockLabeller
from labeling.ports import LabellerError, LabelRequest
from taxonomy.schema import load_taxonomy

TAXONOMY = load_taxonomy("profiles/example/taxonomy/v1.yaml")


def _answer(*pairs):
    return json.dumps({"answers": [{"item": i, "code": c} for i, c in pairs]})


def _labeller():
    return BedrockLabeller(model_id="anthropic.claude-x", taxonomy=TAXONOMY, client=MagicMock())


def test_label_batch_calls_converse_once_per_item():
    with patch(
        "labeling.backends.bedrock.converse", side_effect=[_answer((1, 39)), _answer((1, 0))]
    ) as mock_converse:
        answers = _labeller().label_batch(
            [LabelRequest(text="aceite de oliva"), LabelRequest(text="descuento")]
        )
    assert mock_converse.call_count == 2
    assert answers[0].category == "aceites_y_grasas"
    assert answers[1].abstained is True


def test_empty_batch_returns_empty_without_calling_converse():
    with patch("labeling.backends.bedrock.converse") as mock_converse:
        assert _labeller().label_batch([]) == []
    mock_converse.assert_not_called()


def test_a_bedrockcallerror_becomes_a_labellererror():
    with (
        patch(
            "labeling.backends.bedrock.converse",
            side_effect=BedrockCallError("ThrottlingException: slow down"),
        ),
        pytest.raises(LabellerError, match="ThrottlingException"),
    ):
        _labeller().label_batch([LabelRequest(text="x")])


def test_a_wrong_shaped_reply_raises_labellererror():
    with (
        patch("labeling.backends.bedrock.converse", return_value="no answer here"),
        pytest.raises(LabellerError, match="not a JSON object"),
    ):
        _labeller().label_batch([LabelRequest(text="x")])


def test_system_block_is_identical_across_items_and_user_turn_carries_the_item():
    with patch(
        "labeling.backends.bedrock.converse", side_effect=[_answer((1, 39)), _answer((1, 39))]
    ) as mock_converse:
        _labeller().label_batch(
            [LabelRequest(text="aceite de oliva"), LabelRequest(text="cuaderno rayado")]
        )
    first, second = mock_converse.call_args_list
    assert first.args[2] == second.args[2]
    assert "aceite de oliva" not in first.args[2]
    assert "cuaderno rayado" not in second.args[2]
    assert first.args[3] != second.args[3]
    assert "aceite de oliva" in first.args[3]
    assert "cuaderno rayado" in second.args[3]


def test_examples_go_in_the_user_turn_and_leave_the_system_block_unchanged():
    with patch(
        "labeling.backends.bedrock.converse", side_effect=[_answer((1, 39)), _answer((1, 39))]
    ) as mock_converse:
        _labeller().label_batch(
            [
                LabelRequest(text="aceite de oliva"),
                LabelRequest(
                    text="aceite de oliva", examples=(("aceite de girasol", "aceites_y_grasas"),)
                ),
            ]
        )
    plain, with_examples = mock_converse.call_args_list
    assert plain.args[2] == with_examples.args[2]
    assert "aceite de girasol" not in with_examples.args[2]
    assert "aceite de girasol" in with_examples.args[3]


def test_a_prompt_without_the_marker_is_a_programming_error():
    with (
        patch("labeling.backends.bedrock.build_prompt", return_value="no marker"),
        patch("labeling.backends.bedrock.converse") as mock_converse,
        pytest.raises(ValueError, match="ARTICULOS:"),
    ):
        _labeller().label_batch([LabelRequest(text="x")])
    mock_converse.assert_not_called()


def test_name_reports_the_model():
    assert _labeller().name == "bedrock:anthropic.claude-x"
