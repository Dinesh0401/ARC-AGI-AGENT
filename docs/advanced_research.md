# Advanced research extensions

Baseline verified at commit bcb5bab: 114 tests passed. Open grid cognitive
11/20 versus random 3/20; obstacle maze cognitive 2/20 versus random 8/20.
Transfer experiment: same-family 30/30 (3.07 mean actions), cold start
30/30 (9.9), changed mapping 0/30 (20).

New, unvalidated extensions:
- Adaptive action-memory revision invalidates a rule on a deterministic
  nonzero contradictory displacement. It is inappropriate for noisy or
  stochastic dynamics without additional confirmation.
- Opt-in UCB strategy selector chooses goal search or exploration based
  on observed novelty, not task completion. This is within-episode
  adaptation, not evidence of general meta-learning or a full MCTS.
- Brier and ECE monitor compares prediction confidence with exact
  color/pixel scene agreement on successive observations. Last terminal
  transitions are not currently included. This measures calibration;
  it does not claim that the heuristic probabilities are calibrated.
- Synthetic navigation specialist trains observed action displacement
  rules on seeds 0–19, then uses BFS on documented marker grids.
  The colors of player, goal and walls are explicit task-specific priors.
  Its results are separate from generic cognitive and adaptive policies.
- SDK evaluator is opt-in and does not substitute synthetic tasks or
  claim an official ARC score. Fake-protocol tests are not SDK integration.

Commands:
```sh
python -m benchmark.navigation_benchmark --episodes 20 --seed 3000 --walls 5 --include-cognitive --include-enhanced --output results/enhanced_maze.json
python -m benchmark.transfer_benchmark --output results/action_transfer.json
python -m pytest tests/ -q
pip install arc-agi
python -m benchmark.sdk_evaluation --game ls20 --budget 100 --output results/sdk_run.json
```

SDK command requires actual SDK installation, game availability and any
required credentials. No SDK game has been executed in this change.

## Validated results at 886cfe2

CI run 49614299559 passed 122 full-suite tests and 71 targeted tests.
On the 20-task enhanced maze experiment (seeds 3000–3019), random
solved 5, generic cognitive 3, adaptive cognitive 7, specialist 20,
and oracle 20. The adaptive shift condition solved 0/30, like the
original changed-mapping condition. The new deterministic counterexample
handling includes blocked motions and accounts for walls and boundaries.
Its effect must be measured on the new CI run.

MCTS now performs bounded UCT tree search for explicit action and
observable object-effect goals. Its confidence is heuristic and its
simulated success is not real-world success. BFS and A* distinguish
spatial states and enforce node expansion limits. The generic cognitive
agent still uses its existing beam-search backend by default.
