# Uncertainty-aware planning

The counterfactual ranker compares one-step predicted utility and uncertainty.
The planner retains a confident search proposal unless its predicted
uncertainty exceeds 0.8 and an available action has uncertainty lower by
more than 0.25. This is a conservative heuristic, not calibrated risk
or evidence of better goal completion. The alternative uses uncertainty
alone, so it may move away from the goal. Compare with the original
policy on held-out tasks before claiming improvement.

The ranker has unit tests; integrated planner behavior remains unverified.
