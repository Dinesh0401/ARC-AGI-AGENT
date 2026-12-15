# Held-out-seed cognitive navigation experiment

Research question: does the cognitive pipeline solve synthetic navigation
more efficiently than a uniform random policy under the same action budget?

Protocol: 20 seeded 5x5 layouts (seeds 1000 through 1019), 20 actions per
policy per task, fresh agent for every task. Compare random, cognitive,
and shortest-path positive control. The seed range is disjoint from the
original control experiment; duplicate start/goal layouts are still
possible and this is not a formal held-out task family.

Run:
```sh
python -m benchmark.navigation_benchmark --episodes 20 --seed 1000 --size 5 --max-steps 20 --include-cognitive --output results/cognitive_navigation.json
```

Report completion rate, Wilson intervals, action counts, efficiency and
termination reasons. Do not treat an inconclusive or negative result as
a failed test. The experiment is an exploratory sanity check; the
shortest-path policy knows movement semantics, and none of these results
are official ARC-AGI scores. CI publishes the JSON artifact when the
experiment completes. No cognitive performance number is asserted in
advance.
