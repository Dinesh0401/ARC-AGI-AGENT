from types import SimpleNamespace
from planning.bfs import BFSPlanner
from planning.astar import AStarPlanner
from reasoning.goal_generator import Goal


def scene(x):
    return SimpleNamespace(objects={"p": SimpleNamespace(color=1, centroid=(x, 0), pixels=[(x, 0)])})


def test_search_state_keys_distinguish_positions():
    for cls in (BFSPlanner, AStarPlanner):
        assert cls._state_hash(scene(0)) != cls._state_hash(scene(1))


def test_bfs_detects_movement_goal():
    goal = Goal("movement", {"type": "VerifyHypothesis", "target_obj": "p", "expected_effect": "moves"}, 1, 1, "test")
    planner = BFSPlanner(lambda s, a: scene(s.objects["p"].centroid[0]+1))
    plan = planner.plan(scene(0), goal, ["move"])
    assert plan.actions == ["move"]


def test_search_respects_expansion_cap():
    goal = Goal("missing", {"action": "never"}, 1, 1, "test")
    for cls in (BFSPlanner, AStarPlanner):
        calls = []
        def transition(s, a):
            calls.append(a)
            return scene(len(calls))
        planner = cls(transition, max_nodes=2, max_depth=10)
        assert planner.plan(scene(0), goal, ["a", "b"]) is None
        assert len(calls) <= 4
