# Synthetic navigation benchmark v1

## Motivation

The sample ARCEnvironment currently simulates actions but never sets WIN.
A solvable positive control is necessary to check whether an evaluation
pipeline can distinguish successful and unsuccessful behavior. This
standalone task adds that control without changing the existing simulator.

## Task

A 5x5 grid contains a movable marker (1) and a stationary goal (2), with
a terminal overlap (3). ACTION1/2/3/4 move up/right/down/left respectively;
boundaries clamp movement. Invalid actions consume the step budget.
Reaching the goal wins; exhausting the budget loses. The shortest path
length equals Manhattan distance because there are no obstacles.

## Reproduce

From the repository root, after installing the project's dependencies:

```sh
python -m pytest tests/test_navigation_benchmark.py -q
python -m benchmark.navigation_benchmark --episodes 100 --seed 42 --size 5 --max-steps 20 --output results/navigation_benchmark.json
```

Both policies see identical seeded start/goal pairs with fresh task
instances and equal budgets. The random policy samples the four actions
uniformly using a local PRNG. The shortest-path policy uses the visible
markers and known movement semantics, providing an optimal positive
control, not a learned agent.

## Isolated execution results (15 December 2026)

The new source files and tests were executed in isolation: 24 tests
passed. Full repository integration was not executed because cloning
was unavailable in the test environment.

| Policy | Wins / episodes | Wilson 95% interval | Mean steps (all episodes) | Mean efficiency |
|---|---:|---:|---:|---:|
| Random | 38/100 | 29.10–47.79% | 16.59 | 0.1353 |
| Shortest path | 100/100 | 96.30–100% | 3.16 | 1.0000 |

Efficiency is optimal steps / actual steps on wins and zero on losses.
Intervals are descriptive binomial Wilson intervals; they assume
independent trials and do not establish generalization. Seeds are
consecutive, layouts may repeat, and the random policy's PRNG is
initialized with the same episode seed as the layout generator.

## Scope and limitations

This is a synthetic navigation sanity check, not an official ARC-AGI-3
score or evidence that the cognitive agent generalizes. No cognitive
agent or module ablation has been evaluated here. The full repository
test suite remains to be run. The task is deliberately simple and
does not require discovering hidden rules.

Next steps: validate the cognitive agent on the same task interface,
verify that its existing ablation flags actually disable the intended
modules, and replace hardcoded research conclusions with measured
comparisons before making performance claims.
