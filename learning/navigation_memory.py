"""Opt-in specialist for documented synthetic marker-grid tasks."""
import random
from learning.action_transfer import ActionEvidence, positions, run_episode
from environment.navigation_task import NavigationTask
from environment.maze_task import shortest_route

TASKS = {"synthetic_navigation_v1", "synthetic_maze_v1", "synthetic_hidden_action_v1"}


def train_navigation_memory(episodes=20):
    evidence = ActionEvidence()
    for seed in range(episodes):
        run_episode(NavigationTask(seed), evidence, random.Random(seed), use_plans=False)
    return evidence


class NavigationMemory:
    def __init__(self, prior):
        self.evidence = prior.copy()
        self.previous = None

    def observe(self, obs):
        if obs.get("game_id") not in TASKS:
            self.previous = None
            return
        if self.previous is not None:
            before, action = self.previous
            after, _ = positions(obs)
            frame = obs['frame']
            walls = {(r,c) for r,row in enumerate(frame) for c,v in enumerate(row) if v == 4}
            self.evidence.observe_deterministic(action, before, after, len(frame), walls)
            self.previous = None

    def suggest(self, obs):
        if obs.get("game_id") not in TASKS or obs.get("done"):
            return None
        start, goal = positions(obs)
        frame = obs["frame"]
        walls = {(r,c) for r,row in enumerate(frame) for c,v in enumerate(row) if v == 4}
        mapping = {a: d for a,d in self.evidence.reliable_mapping().items()
                   if a in obs["available_actions"]}
        route = shortest_route(start, goal, len(frame), walls, mapping)
        return route[0] if route else None

    def remember(self, obs, action):
        if obs.get("game_id") in TASKS and isinstance(action, str):
            self.previous = (positions(obs)[0], action)
