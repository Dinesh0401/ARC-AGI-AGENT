# Seed isolation in the sample comparison

Run `python -m benchmark.compare_agents --episodes 5 --game sample_game --seed 42`.

RandomAgent now owns a Python random.Random instance; the simulated
ARCEnvironment owns a NumPy Generator. The head-to-head comparison
starts each environment from the same seed rather than sharing one
environment instance. Identical reset counts yield identical layouts.

Limitations: in-episode RESET actions consume a new environment draw,
so later episode layouts can diverge between policies. This is initial
seed isolation, not fully matched episode evaluation. The cognitive
agent's internal seed handling has not been validated. The sample
simulator still cannot produce a WIN. Use the synthetic navigation
benchmark for a solvable matched-task control. No benchmark improvement
is claimed by this change.
