import pytest
from analysis.failure_diagnosis import diagnose_episode

def test_diagnosis_reports_observations_not_causes():
    result = diagnose_episode("GAME_OVER", 8, 8, 2)
    assert result["termination"] == "budget_exhausted"
    assert result["invalid_action_rate"] == .25
    assert result["causal_failure_reason"] is None
    assert diagnose_episode("WIN", 8, 8)["termination"] == "solved"
    assert diagnose_episode("GAME_OVER", 1, 8)["termination"] == "environment_terminal"

def test_diagnosis_validates_budget():
    with pytest.raises(ValueError):
        diagnose_episode("GAME_OVER", 9, 8)
