import pytest

from rlvr.objectives import clipped_token_loss
from submission.stretch.json_verifier import verify_json
from submission.stretch.sequence_objective import sequence_loss


@pytest.mark.parametrize(("text", "answer", "truncated", "expected"), [
    ('{"net_quantity": -12}', "-12", False, 1.0),
    ('{"net_quantity": 0}', "0", False, 1.0),
    ('{"net_quantity": 4, "net_quantity": 12}', "12", False, 0.0),
    (r'{"net_quantity": 12, "net\u005fquantity": 12}', "12", False, 0.0),
    ('{"net_quantity": true}', "1", False, 0.0),
    ('{"net_quantity": false}', "0", False, 0.0),
    ('{"net_quantity": 13}', "12", False, 0.0),
    ('{"net_quantity": 12.0}', "12", False, 0.0),
    ('{"net_quantity": "12"}', "12", False, 0.0),
    ('{"net_quantity": 12, "other": 0}', "12", False, 0.0),
    ('{"net_quantity": 12} extra', "12", False, 0.0),
    ('{"net_quantity": 12}', "12", True, 0.0),
])
def test_json_verifier(text, answer, truncated, expected):
    assert verify_json(text, answer, truncated) == expected


def test_sequence_clipping_differs_from_token_clipping():
    ratios = [0.5, 2.0]
    assert sequence_loss(ratios, advantage=1.0) == pytest.approx(-1.0)
    assert sum(clipped_token_loss(value, 1.0) for value in ratios) / 2 == pytest.approx(-0.85)


@pytest.mark.parametrize(("ratios", "advantage", "expected"), [
    ([1.0, 2.25], 1.0, -1.2),
    ([1.0, 0.25], -1.0, 0.8),
    ([0.0, 2.0], -1.0, 0.8),
])
def test_sequence_clipping_bounds(ratios, advantage, expected):
    assert sequence_loss(ratios, advantage) == pytest.approx(expected)


@pytest.mark.parametrize("ratios", [[], [-0.1, 1.0], [float("nan")], [True]])
def test_sequence_rejects_invalid_ratios(ratios):
    with pytest.raises(ValueError):
        sequence_loss(ratios, 1.0)
