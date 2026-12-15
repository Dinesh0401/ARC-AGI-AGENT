"""Learn which visible action contexts change the final observed frame."""
from collections import Counter
import hashlib
import math
import numpy as np
from agents.base import BaseAgent
from agents.frontier_agent import candidate_actions
from integration.observation import normalize_frame


def final_grid(obs):
    arr = np.asarray(normalize_frame(obs["frame"]))
    return arr[-1] if arr.ndim == 3 else arr


def final_key(obs):
    arr = final_grid(obs)
    return hashlib.sha256(str(arr.shape).encode() + arr.astype("<i8").tobytes()).hexdigest()


def action_context(grid, action):
    if isinstance(action, tuple):
        _, x, y = action
        return ("click_color", int(grid[y, x]))
    return ("discrete", action)


class EffectGuidedAgent(BaseAgent):
    """Online contextual bandit over visible actions; frame change is a proxy."""
    def __init__(self, seed=42, sample_size=64):
        if sample_size < 1:
            raise ValueError("positive sample size required")
        super().__init__("EffectGuidedAgent")
        self.seed = seed
        self.sample_size = sample_size
        self.reset()

    def reset(self):
        super().reset()
        self.rng = np.random.default_rng(self.seed)
        self.trials = Counter()
        self.effects = Counter()
        self.attempts = Counter()
        self.previous = None
        self.observed = set()

    def is_done(self, frames, latest_frame):
        return latest_frame.get("status") in ("WIN", "GAME_OVER")

    def context_bonus(self, context):
        return 0.0

    def choose_action(self, frames, latest_frame):
        grid = final_grid(latest_frame)
        key = final_key(latest_frame)
        if self.previous is not None:
            before, context = self.previous
            self.trials[context] += 1
            self.effects[context] += int(before != key)
        self.observed.add(key)
        actions = candidate_actions(latest_frame, object_clicks=True)
        if "ACTION6" in latest_frame.get("available_actions", []):
            h, w = grid.shape
            sample = self.rng.choice(h*w, size=min(h*w,self.sample_size), replace=False)
            actions.extend(("ACTION6", int(i%w), int(i//w)) for i in sample)
        actions = list(dict.fromkeys(actions))
        if not actions:
            self.previous = None
            return None
        total = sum(self.trials.values())
        def score(action):
            context = action_context(grid, action)
            n = self.trials[context]
            posterior = (self.effects[context]+1)/(n+2)
            bonus = .5 * math.sqrt(math.log(total+2)/(n+1))
            return posterior + bonus + self.context_bonus(context) - 2*self.attempts[(key,action)]
        best = max(score(a) for a in actions)
        ties = [a for a in actions if score(a) == best]
        action = ties[int(self.rng.integers(len(ties)))]
        self.attempts[(key, action)] += 1
        self.previous = (key, action_context(grid, action))
        return action
