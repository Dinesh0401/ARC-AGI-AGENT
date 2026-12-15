"""Opt-in cognitive policy with observation-driven stall recovery."""
from agents.cognitive_agent import CognitiveAgent
from agents.frontier_agent import FrontierAgent, observation_key

class GuardedCognitiveAgent(CognitiveAgent):
    def __init__(self, seed=42, stall_limit=3, object_clicks=False):
        if stall_limit < 1:
            raise ValueError("positive stall limit required")
        self.frontier = FrontierAgent(seed=seed, object_clicks=object_clicks)
        self.stall_limit = stall_limit
        self.stall_count = 0
        self.last_key = None
        super().__init__(seed=seed, trace_file=None, adaptive_planning=True)

    def reset(self):
        super().reset()
        self.frontier.reset()
        self.stall_count = 0
        self.last_key = None

    def choose_action(self, frames, latest_frame, human_action=None):
        key = observation_key(latest_frame)
        self.stall_count = self.stall_count + 1 if key == self.last_key else 0
        self.last_key = key
        proposal = self.frontier.choose_action(frames, latest_frame)
        available = latest_frame.get("available_actions", [])
        click_only = "ACTION6" in available and not any(a not in ("RESET", "ACTION6") for a in available)
        override = human_action
        if override is None and proposal is not None and (self.stall_count >= self.stall_limit or click_only):
            override = f"ACTION6({proposal[1]},{proposal[2]})" if isinstance(proposal, tuple) else proposal
        actual = super().choose_action(frames, latest_frame, human_action=override)
        if actual is not None:
            self.frontier.replace_proposal(actual)
        return actual
