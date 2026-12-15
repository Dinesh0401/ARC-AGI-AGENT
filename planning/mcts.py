"""Bounded UCT search for explicit action and observable object goals."""
from dataclasses import dataclass, field
import math
import random
from .planner import Planner, Plan


@dataclass
class Node:
    state: object
    path: tuple = ()
    children: list = field(default_factory=list)
    untried: list = field(default_factory=list)
    visits: int = 0
    total: float = 0.0


class MCTSPlanner(Planner):
    def __init__(self, transition_func, iterations=64, max_depth=4, seed=42):
        super().__init__(transition_func)
        if iterations < 1 or max_depth < 1:
            raise ValueError("positive iteration and depth budgets required")
        self.iterations = iterations
        self.max_depth = max_depth
        self.seed = seed

    @staticmethod
    def _satisfied(state, initial, path, goal):
        conditions = goal.target_conditions
        action = conditions.get("action") or conditions.get("target_action")
        if action and path and path[-1] == action:
            return True
        if conditions.get("type") == "Reach":
            target = conditions.get("target_id")
            if target not in state.objects or target not in initial.objects:
                return False
            # An observable proxy for interaction, not a confirmed game objective.
            return any(oid != target and obj.centroid == state.objects[target].centroid
                       and oid in initial.objects
                       and initial.objects[oid].centroid != initial.objects[target].centroid
                       for oid, obj in state.objects.items())
        target = conditions.get("target_obj")
        effect = conditions.get("expected_effect")
        if not target or target not in state.objects or target not in initial.objects:
            return False
        now, old = state.objects[target], initial.objects[target]
        return ((effect == "moves" and now.centroid != old.centroid)
                or (effect == "changes_color" and now.color != old.color))

    def plan(self, initial_state, goal, available_actions):
        actions = list(dict.fromkeys(available_actions))
        if not actions:
            return None
        rng = random.Random(self.seed)
        root = Node(initial_state, untried=actions.copy())
        best = None
        simulations = 0
        for _ in range(self.iterations):
            node = root
            ancestry = [node]
            while len(node.path) < self.max_depth and not self._satisfied(node.state, initial_state, node.path, goal):
                if node.untried:
                    action = node.untried.pop(rng.randrange(len(node.untried)))
                    node = Node(self.transition_func(node.state, action), node.path + (action,),
                                untried=actions.copy())
                    ancestry[-1].children.append(node)
                    ancestry.append(node)
                    break
                if not node.children:
                    break
                node = max(node.children, key=lambda c: c.total / c.visits +
                           math.sqrt(2 * math.log(max(1, node.visits)) / c.visits))
                ancestry.append(node)
            state, path = node.state, node.path
            while len(path) < self.max_depth and not self._satisfied(state, initial_state, path, goal):
                action = rng.choice(actions)
                state = self.transition_func(state, action)
                path = path + (action,)
            success = bool(path) and self._satisfied(state, initial_state, path, goal)
            reward = 1.0 / len(path) if success else 0.0
            simulations += 1
            if success and (best is None or len(path) < len(best)):
                best = path
            for visited in ancestry:
                visited.visits += 1
                visited.total += reward
        if best is None:
            return None
        return Plan(actions=list(best), estimated_cost=float(len(best)),
                    confidence=0.5, planner_name="mcts", expected_reward=1.0,
                    metrics={"simulations": simulations, "model_goal_satisfied": True,
                             "confidence_is_heuristic": True})
