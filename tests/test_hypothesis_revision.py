from types import SimpleNamespace
from reasoning.hypothesis_engine import HypothesisEngine, HypothesisStatus

def test_verified_hypothesis_can_be_refuted():
    engine = HypothesisEngine()
    key = engine.add_hypothesis("object moves", "a", "ACTION1", "moves", .95)
    old = SimpleNamespace(objects={"a": SimpleNamespace(centroid=(0, 0))})
    engine.evaluate_action_results("ACTION1", old, old, None)
    assert engine.hypotheses[key].status == HypothesisStatus.ACTIVE
    engine.evaluate_action_results("ACTION1", old, old, None)
    assert engine.hypotheses[key].status == HypothesisStatus.REJECTED

def test_missing_object_is_not_negative_evidence():
    engine = HypothesisEngine()
    key = engine.add_hypothesis("object moves", "a", "ACTION1", "moves")
    empty = SimpleNamespace(objects={})
    engine.evaluate_action_results("ACTION1", empty, empty, None)
    assert engine.hypotheses[key].confidence == .5
