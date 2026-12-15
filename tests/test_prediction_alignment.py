from types import SimpleNamespace
from agents.multi_agent_system import Blackboard, TraceLog
from agents.world_model_agent import WorldModelAgent
from agents.cognitive_agent import CognitiveAgent


def test_shared_prediction_engine():
    agent = CognitiveAgent(trace_file=None)
    assert agent.world_model_agent.prediction_engine is agent.hypothesis_agent.prediction_engine


def test_prediction_matches_selected_action():
    calls = []
    scene = object()
    class Model:
        def evaluate_action(self, state, action):
            calls.append((state, action))
            return SimpleNamespace(predicted_state=state, confidence=.5, uncertainty=.5)
    bb = Blackboard(TraceLog(None))
    bb.observations["current_scene"] = scene
    bb.plans["selected_action"] = "ACTION3"
    agent = WorldModelAgent(bb, Model())
    agent.run()
    assert calls == [(scene, "ACTION3")]
    assert bb.predictions["predicted_action"] == "ACTION3"
    bb.plans["selected_action"] = "RESET"
    agent.run()
    assert bb.predictions["predicted_state"] is None
