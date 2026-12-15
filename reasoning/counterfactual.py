"""Model-based one-step counterfactual comparisons; estimates, not observations."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Candidate:
    action: str
    value: float
    uncertainty: float
    score: float


def rank_actions(state, actions, predict, value, risk_weight=1.0):
    if not math.isfinite(risk_weight) or risk_weight < 0:
        raise ValueError("risk_weight must be finite and nonnegative")
    candidates = []
    for action in dict.fromkeys(actions):
        prediction = predict(state, action)
        utility = float(value(prediction.predicted_state))
        uncertainty = float(prediction.uncertainty)
        if not math.isfinite(utility) or not 0 <= uncertainty <= 1:
            raise ValueError("invalid candidate estimate")
        candidates.append(Candidate(action, utility, uncertainty,
                                    utility - risk_weight * uncertainty))
    return sorted(candidates, key=lambda candidate: (-candidate.score, candidate.action))
