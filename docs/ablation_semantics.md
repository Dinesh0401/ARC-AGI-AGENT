# Ablation intervention semantics

- enable_learning=False: skip transition/hypothesis updates and critic pruning.
- enable_planning=False: skip goal-directed search; retain curiosity exploration and stall handling.
- enable_memory=False: reset episode memory and planner history each decision; retain current-observation memory and learned rules. This is a short-term memory intervention, not removal of every memory store.
- enable_world_model=False: skip model prediction, hypothesis learning, critic, and model-based planning; choose a seeded model-free action. This is a combined intervention, not an isolated causal effect.

All flags are stored on the agent. Smoke tests cover learning, planning and model-free fallback. Full suite and memory intervention behavior still require execution. No causal attribution is claimed.
