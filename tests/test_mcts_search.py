from types import SimpleNamespace
from planning.mcts import MCTSPlanner
from reasoning.goal_generator import Goal


def test_mcts_uses_transitions_to_find_object_effect():
    def state(x):
        return SimpleNamespace(objects={"p": SimpleNamespace(centroid=(x, 0), color=1)})
    def transition(s, a):
        return state(s.objects["p"].centroid[0] + int(a == "move"))
    planner = MCTSPlanner(transition, iterations=32, seed=7)
    goal = Goal("move", {"target_obj": "p", "expected_effect": "moves"}, 1, 1, "test")
    result = planner.plan(state(0), goal, ["wait", "move"])
    assert result.actions == ["move"]
    assert result.metrics["simulations"] == 32


def test_mcts_returns_none_for_unreachable_goal():
    state = SimpleNamespace(objects={})
    planner = MCTSPlanner(lambda s, a: s, iterations=8)
    goal = Goal("unknown", {"action": "missing"}, 1, 1, "test")
    assert planner.plan(state, goal, ["wait"]) is None
