"""Observation-only graph exploration; no game-specific rules or hidden state."""
from collections import Counter, deque
import hashlib
import json
import random
from agents.base import BaseAgent
from integration.observation import normalize_frame
from perception.click_candidates import click_candidates


def observation_key(obs):
    frame = normalize_frame(obs["frame"])
    return hashlib.sha256(json.dumps(frame, separators=(",", ":")).encode()).hexdigest()


def candidate_actions(obs, click_limit=16, object_clicks=False):
    """Bound click exploration to regularly spaced visible grid coordinates."""
    actions = []
    for action in obs.get("available_actions", []):
        if action == "RESET":
            continue
        if action != "ACTION6":
            actions.append(action)
            continue
        if object_clicks:
            actions.extend(("ACTION6", x, y) for x,y in click_candidates(obs["frame"], click_limit))
            continue
        shape = obs.get("grid_shape")
        if not shape:
            import numpy as np
            shape = np.asarray(obs["frame"]).shape[-2:]
        h, w = map(int, shape[-2:])
        if h < 1 or w < 1:
            continue
        side = max(1, int(click_limit ** .5))
        ys = sorted({round(i * (h-1) / max(1, side-1)) for i in range(side)})
        xs = sorted({round(i * (w-1) / max(1, side-1)) for i in range(side)})
        actions.extend(("ACTION6", x, y) for y in ys for x in xs)
    return list(dict.fromkeys(actions))


class FrontierAgent(BaseAgent):
    """Explore untried actions, then navigate observed transitions to a frontier."""
    def __init__(self, seed=42, name="FrontierAgent", max_states=5000, object_clicks=False):
        super().__init__(name)
        if max_states < 1:
            raise ValueError('max_states must be positive')
        self.seed, self.max_states = seed, max_states
        self.object_clicks = object_clicks
        self.reset()

    def reset(self):
        super().reset()
        self.rng = random.Random(self.seed)
        self.edges = {}
        self.available = {}
        self.attempts = Counter()
        self.previous = None

    def is_done(self, frames, latest_frame):
        return latest_frame.get("status") in ("WIN", "GAME_OVER")

    def candidate_pool(self, obs, key):
        return candidate_actions(obs, object_clicks=self.object_clicks)

    def choose_action(self, frames, latest_frame):
        key = observation_key(latest_frame)
        actions = self.candidate_pool(latest_frame, key)
        if not actions:
            return None
        if key not in self.available and len(self.available) >= self.max_states:
            evicted = next(iter(self.available))
            del self.available[evicted]
            self.attempts = Counter({k: n for k, n in self.attempts.items() if k[0] != evicted})
            for edge in list(self.edges):
                if edge[0] == evicted or evicted in self.edges[edge]:
                    del self.edges[edge]
        self.available[key] = actions
        if self.previous is not None:
            source, action = self.previous
            if source in self.available:
                self.edges.setdefault((source, action), Counter())[key] += 1
        fresh = [a for a in actions if not self.attempts[(key, a)]]
        if fresh:
            chosen = self.rng.choice(fresh)
        else:
            chosen = self._route_to_frontier(key)
            if chosen not in actions:
                minimum = min(self.attempts[(key, a)] for a in actions)
                chosen = self.rng.choice([a for a in actions if self.attempts[(key, a)] == minimum])
        self.attempts[(key, chosen)] += 1
        self.previous = (key, chosen)
        return chosen

    def replace_proposal(self, actual):
        """Record the executed action rather than an unused exploration proposal."""
        if self.previous is None:
            return
        key, proposed = self.previous
        if proposed != actual:
            self.attempts[(key, proposed)] -= 1
            if self.attempts[(key, proposed)] <= 0:
                del self.attempts[(key, proposed)]
            self.attempts[(key, actual)] += 1
            self.previous = (key, actual)

    def _route_to_frontier(self, start):
        queue = deque([(start, None)])
        visited = {start}
        while queue:
            state, first = queue.popleft()
            if state != start and any(not self.attempts[(state, a)] for a in self.available.get(state, [])):
                return first
            for action in self.available.get(state, []):
                outcomes = self.edges.get((state, action))
                # Do not plan across ambiguous observed transitions.
                if not outcomes or len(outcomes) != 1:
                    continue
                nxt = next(iter(outcomes))
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt, action if first is None else first))
        return None
