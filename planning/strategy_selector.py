"""Small online strategy selector with observed-reward feedback."""
from math import log, sqrt


class StrategySelector:
    def __init__(self, names, exploration=1.0):
        self.names = tuple(names)
        if not self.names or len(set(self.names)) != len(self.names) or exploration < 0:
            raise ValueError("distinct strategies and nonnegative exploration required")
        self.exploration = exploration
        self.counts = {name: 0 for name in self.names}
        self.rewards = {name: 0.0 for name in self.names}

    def select(self, available):
        choices = [n for n in self.names if n in available]
        if not choices:
            return None
        for name in choices:
            if not self.counts[name]:
                return name
        total = sum(self.counts.values())
        return max(choices, key=lambda n: self.rewards[n] / self.counts[n] +
                   self.exploration * sqrt(log(total + 1) / self.counts[n]))

    def observe(self, name, reward):
        if name not in self.counts or not 0 <= reward <= 1:
            raise ValueError("invalid strategy or reward")
        self.counts[name] += 1
        self.rewards[name] += reward
