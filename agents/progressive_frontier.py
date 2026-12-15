"""Expand click coverage beyond initial object proposals on repeated observations."""
import hashlib
import random
import numpy as np
from agents.frontier_agent import FrontierAgent


class ProgressiveFrontierAgent(FrontierAgent):
    def __init__(self, seed=42, max_states=5000, expansion_batch=16):
        if expansion_batch < 1:
            raise ValueError("positive expansion batch required")
        self.expansion_batch = expansion_batch
        super().__init__(seed=seed, max_states=max_states, object_clicks=True)

    def candidate_pool(self, obs, key):
        base = super().candidate_pool(obs, key)
        if "ACTION6" not in obs.get("available_actions", []):
            return base
        # Retain explored actions for routing, but expand only after the current
        # candidate pool has been tried. Never repeat a click while new ones remain.
        prior = [a for a in self.available.get(key, []) if isinstance(a, tuple) and a[0] == "ACTION6"]
        pool = list(dict.fromkeys(base + prior))
        if any(not self.attempts[(key,a)] for a in pool):
            return pool
        h,w = np.asarray(obs["frame"]).shape[-2:]
        order = list(range(h*w))
        salt = int(hashlib.sha256(f"{self.seed}:{key}".encode()).hexdigest()[:16],16)
        random.Random(salt).shuffle(order)
        existing = set(pool)
        fresh = []
        for idx in order:
            y,x = divmod(idx,w)
            action = ("ACTION6", x, y)
            if action not in existing and not self.attempts[(key,action)]:
                fresh.append(action)
                if len(fresh) >= self.expansion_batch:
                    break
        return pool + fresh
