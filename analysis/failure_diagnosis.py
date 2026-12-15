"""Descriptive failure labels, never inferred causes."""

def diagnose_episode(status, steps, budget, invalid_actions=0):
    if budget < 1 or not 0 <= steps <= budget or not 0 <= invalid_actions <= steps:
        raise ValueError("inconsistent episode counts")
    if status == "WIN":
        termination = "solved"
    elif steps == budget:
        termination = "budget_exhausted"
    elif status == "GAME_OVER":
        termination = "environment_terminal"
    else:
        termination = "unfinished"
    return {"termination": termination, "invalid_actions": invalid_actions,
            "invalid_action_rate": invalid_actions / steps if steps else 0.0,
            "causal_failure_reason": None}
