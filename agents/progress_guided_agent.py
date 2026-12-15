"""Credit recent observed action contexts when the SDK confirms level progress."""
from collections import Counter, deque
from agents.effect_guided_agent import EffectGuidedAgent


class ProgressGuidedAgent(EffectGuidedAgent):
    def __init__(self, seed=42, sample_size=64, credit_horizon=12, decay=.8):
        if credit_horizon < 1 or not 0 < decay <= 1:
            raise ValueError("invalid credit configuration")
        self.credit_horizon = credit_horizon
        self.decay = decay
        super().__init__(seed=seed, sample_size=sample_size)
        self.name = "ProgressGuidedAgent"

    def reset(self):
        super().reset()
        self.progress_credit = Counter()
        self.recent_contexts = deque(maxlen=self.credit_horizon)
        self.last_level = None

    def observe_progress(self, level):
        # Missing feedback is unknown, not a completed level.
        if level is None:
            return
        level = int(level)
        if self.last_level is not None and level > self.last_level:
            for age, context in enumerate(reversed(self.recent_contexts)):
                self.progress_credit[context] += (level-self.last_level) * self.decay**age
            self.recent_contexts.clear()
        elif self.last_level is not None and level < self.last_level:
            self.recent_contexts.clear()
        self.last_level = level

    def context_bonus(self, context):
        # Bounded heuristic, not a causal attribution or calibrated value.
        return min(1.0, self.progress_credit[context] / (1+self.trials[context]))

    def choose_action(self, frames, latest_frame):
        self.observe_progress(latest_frame.get("levels_completed"))
        action = super().choose_action(frames, latest_frame)
        if self.previous is not None:
            self.recent_contexts.append(self.previous[1])
        return action

    def record_step(self, observation, action, reward, status, **kwargs):
        super().record_step(observation, action, reward, status, **kwargs)
        # Include terminal transitions even if there is no subsequent decision.
        info = kwargs.get("info") or {}
        self.observe_progress(info.get("levels_completed"))
