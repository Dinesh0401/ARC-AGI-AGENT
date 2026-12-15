"""Versioned, observation-only replay with content-addressed frame storage."""
from agents.effect_guided_agent import final_grid, final_key
import numpy as np


class EpisodeReplay:
    def __init__(self, initial):
        self.frames = {}
        self.events = []
        self.initial_key = self._store(initial)

    def _store(self, observation):
        key = final_key(observation)
        if key not in self.frames:
            self.frames[key] = final_grid(observation).tolist()
        return key

    def append(self, action, observation):
        self.events.append({"step":len(self.events)+1,"action":action,
                            "frame_key":self._store(observation),
                            "levels_completed":observation.get("levels_completed"),
                            "status":observation["status"]})

    def export(self):
        return {"schema_version":1,"initial_key":self.initial_key,
                "frames":self.frames,"events":self.events}


def replay_frame(replay, step):
    if replay.get("schema_version") != 1:
        raise ValueError("unsupported replay schema")
    events = replay["events"]
    if not 0 <= step <= len(events):
        raise ValueError("step out of range")
    key = replay["initial_key"] if step == 0 else events[step-1]["frame_key"]
    grid = replay["frames"][key]
    if final_key({"frame":grid}) != key:
        raise ValueError("frame integrity mismatch")
    return np.asarray(grid)
