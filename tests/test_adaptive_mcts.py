from agents.cognitive_agent import CognitiveAgent
from planning.planner import Plan
from reasoning.goal_generator import Goal
from types import SimpleNamespace

def test_adaptive_planner_invokes_mcts_for_supported_goal(monkeypatch):
    agent = CognitiveAgent(adaptive_planning=True, trace_file=None)
    planner = agent.planner_agent
    scene = SimpleNamespace(objects={"p": SimpleNamespace(color=1, centroid=(0, 0))})
    agent.blackboard.observations.update(current_scene=scene, available_actions=["ACTION1"])
    agent.blackboard.goals["active_goals"] = [Goal("test", {"action": "ACTION1"}, 1, 1, "test")]
    monkeypatch.setattr(planner.strategy, "select", lambda choices: "mcts" if "mcts" in choices else "explore")
    calls = []
    def plan(*args):
        calls.append(True)
        return Plan(["ACTION1"], 1, .5, "mcts", metrics={"model_goal_satisfied": True})
    monkeypatch.setattr(planner.mcts, "plan", plan)
    monkeypatch.setattr(planner.prediction_engine, "evaluate_action", lambda *args: SimpleNamespace(uncertainty=.5, predicted_state=scene))
    planner.run()
    assert calls
    assert agent.blackboard.plans["selected_action"] == "ACTION1"
    assert planner.last_strategy == "mcts"
