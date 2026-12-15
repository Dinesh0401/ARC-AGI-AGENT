import pytest
from analysis.research_results import summarize_report

def test_results_are_recomputed_not_copied():
    report = {"official_arc_score": False, "summary": {"random": {"wins": 99}},
              "episodes": [{"policy": "random", "seed": 1, "win": True, "steps": 4},
                           {"policy": "random", "seed": 2, "win": False, "steps": 20}]}
    row = summarize_report(report)[0]
    assert row["wins"] == 1
    assert row["win_rate"] == .5
    assert row["mean_steps"] == 12

def test_invalid_or_duplicate_data_rejected():
    with pytest.raises(ValueError):
        summarize_report({"official_arc_score": True, "episodes": []})
    row = {"policy": "random", "seed": 1, "win": True, "steps": 2}
    with pytest.raises(ValueError):
        summarize_report({"official_arc_score": False, "episodes": [row, row]})
