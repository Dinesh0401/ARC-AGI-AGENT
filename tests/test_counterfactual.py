from types import SimpleNamespace
import pytest
from reasoning.counterfactual import rank_actions

def test_risk_penalty_changes_ranking():
    def predict(state, action):
        return SimpleNamespace(predicted_state=10 if action == "A" else 9,
                               uncertainty=1 if action == "A" else 0)
    assert rank_actions(None, ["A", "B"], predict, float, 0)[0].action == "A"
    assert rank_actions(None, ["A", "B"], predict, float, 2)[0].action == "B"

def test_empty_and_invalid_inputs():
    assert rank_actions(None, [], None, None) == []
    with pytest.raises(ValueError):
        rank_actions(None, [], None, None, -1)
