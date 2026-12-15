from memory import CognitiveMemory
from reasoning.inference_engine import InferenceEngine
from reasoning.hypothesis_manager import HypothesisManager

def test_scalar_mismatch_and_list_membership():
    mem = CognitiveMemory()
    mem.semantic.add_rule({"color": 2}, {"action_or_fact": "ACTION1"})
    mem.semantic.add_rule({"neighbors": "b"}, {"action_or_fact": "ACTION2"})
    mem.knowledge_base.update_fact("a", {"color": 1, "neighbors": ["b"]})
    ids = InferenceEngine(mem.semantic, mem.knowledge_base, HypothesisManager(mem.belief_memory)).infer()
    assert len(ids) == 1
    assert "ACTION2" in mem.belief_memory.get_belief(ids[0]).hypothesis
