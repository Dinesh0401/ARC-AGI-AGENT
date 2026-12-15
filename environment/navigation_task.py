"""Solvable synthetic grid navigation task (not an official ARC-AGI game)."""
import random


class NavigationTask:
    ACTIONS = {"ACTION1": (-1, 0), "ACTION2": (0, 1),
               "ACTION3": (1, 0), "ACTION4": (0, -1)}
    game_id = "synthetic_navigation_v1"

    def __init__(self, seed: int, size: int = 5, max_steps: int = 20):
        if size < 2 or max_steps < 1:
            raise ValueError("size >= 2 and max_steps >= 1 required")
        self.seed, self.size, self.max_steps = seed, size, max_steps
        self.grid_size = (size, size)
        self.reset()

    def reset(self):
        rng = random.Random(self.seed)
        start, goal = rng.sample(range(self.size ** 2), 2)
        self.position = divmod(start, self.size)
        self.goal = divmod(goal, self.size)
        self.optimal_steps = sum(abs(a - b) for a, b in zip(self.position, self.goal))
        self.current_step = self.invalid_actions = 0
        self.status = "NOT_FINISHED"
        return self._observation()

    def _observation(self):
        frame = [[0] * self.size for _ in range(self.size)]
        r, c = self.goal
        frame[r][c] = 2
        r, c = self.position
        frame[r][c] = 1 if self.position != self.goal else 3
        return {"game_id": self.game_id, "step": self.current_step,
                "frame": frame, "grid_shape": [self.size, self.size],
                "available_actions": list(self.ACTIONS), "status": self.status,
                "done": self.status != "NOT_FINISHED", "reward": float(self.status == "WIN")}

    def step(self, action):
        if self.status != "NOT_FINISHED":
            raise RuntimeError("reset before stepping a finished task")
        previous = self._observation()["frame"]
        self.current_step += 1
        if isinstance(action, str) and action in self.ACTIONS:
            dr, dc = self.ACTIONS[action]
            r, c = self.position
            self.position = (max(0, min(self.size - 1, r + dr)),
                             max(0, min(self.size - 1, c + dc)))
        else:
            self.invalid_actions += 1
        if self.position == self.goal:
            self.status = "WIN"
        elif self.current_step >= self.max_steps:
            self.status = "GAME_OVER"
        obs = self._observation()
        diff = sum(a != b for row1, row2 in zip(previous, obs["frame"])
                   for a, b in zip(row1, row2))
        obs["diff_cells"] = diff
        return obs, obs["reward"], obs["done"], {"game_id": self.game_id,
                "status": self.status, "diff_cells": diff, "step": self.current_step,
                "action": action, "invalid_actions": self.invalid_actions}
