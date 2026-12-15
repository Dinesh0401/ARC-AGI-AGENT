import pytest
from analysis.paired_evaluation import paired_win_difference

def test_paired_effect_and_reproducibility():
    rows = [{"policy": p, "seed": s, "win": p == "cognitive"} for p in ("random", "cognitive") for s in range(4)]
    result = paired_win_difference(rows, "cognitive", "random", samples=100)
    assert result["difference"] == 1
    assert result["bootstrap_95"] == [1, 1]
    assert result == paired_win_difference(rows, "cognitive", "random", samples=100)

def test_unmatched_pairs_rejected():
    with pytest.raises(ValueError):
        paired_win_difference([{"policy": "random", "seed": 1, "win": True}], "cognitive", "random")
