"""Seeded, solvable synthetic mazes with visible obstacles and a BFS oracle."""
from collections import deque
import random
from environment.navigation_task import NavigationTask


def shortest_route(start, goal, size, walls, actions=None):
    actions = NavigationTask.ACTIONS if actions is None else actions
    queue = deque([(start, [])])
    seen = {start}
    while queue:
        pos, route = queue.popleft()
        if pos == goal:
            return route
        for action, (dr, dc) in actions.items():
            nxt = (pos[0] + dr, pos[1] + dc)
            if all(0 <= x < size for x in nxt) and nxt not in walls and nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, route + [action]))
    return None


class MazeTask(NavigationTask):
    game_id = "synthetic_maze_v1"

    def __init__(self, seed, size=5, max_steps=20, walls=5):
        if not 0 <= walls <= size * size - 2:
            raise ValueError("invalid wall count")
        self.wall_count = walls
        super().__init__(seed, size, max_steps)

    def reset(self):
        rng = random.Random(self.seed)
        cells = [(r, c) for r in range(self.size) for c in range(self.size)]
        for _ in range(200):
            start, goal, *blocked = rng.sample(cells, self.wall_count + 2)
            route = shortest_route(start, goal, self.size, set(blocked))
            if route is not None and len(route) <= self.max_steps:
                self.position, self.goal, self.walls = start, goal, set(blocked)
                self.optimal_steps = len(route)
                self.current_step = self.invalid_actions = 0
                self.status = "NOT_FINISHED"
                return self._observation()
        raise ValueError("could not generate a solvable maze within attempt budget")

    def _observation(self):
        obs = super()._observation()
        for r, c in self.walls:
            obs["frame"][r][c] = 4
        return obs

    def step(self, action):
        if self.status != "NOT_FINISHED":
            raise RuntimeError("reset before stepping a finished task")
        # A collision consumes an action but does not move the player.
        if isinstance(action, str) and action in self.ACTIONS:
            dr, dc = self.ACTIONS[action]
            if (self.position[0] + dr, self.position[1] + dc) in self.walls:
                self.current_step += 1
                if self.current_step >= self.max_steps:
                    self.status = "GAME_OVER"
                obs = self._observation()
                obs["diff_cells"] = 0
                return obs, 0.0, obs["done"], {"game_id": self.game_id, "status": self.status,
                    "diff_cells": 0, "step": self.current_step, "action": action,
                    "invalid_actions": self.invalid_actions, "blocked": True}
        return super().step(action)


def maze_oracle(obs):
    frame = obs["frame"]
    positions = {v: (r, c) for r, row in enumerate(frame) for c, v in enumerate(row) if v in (1, 2)}
    walls = {(r, c) for r, row in enumerate(frame) for c, v in enumerate(row) if v == 4}
    route = shortest_route(positions[1], positions[2], len(frame), walls)
    if not route:
        raise ValueError("oracle requires a reachable nonterminal goal")
    return route[0]
