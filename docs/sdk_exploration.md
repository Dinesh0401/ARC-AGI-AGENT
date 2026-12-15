# Observation-graph exploration and SDK comparisons

Previous merged implementation: 132 tests passed; actual ls20 SDK run
executed 40 actions without solving the game. This branch adds a separate
frontier policy that learns visible-frame transition edges and tries
unexplored state/action pairs. It may fail under partial observability,
stochastic transitions, or visually identical states with hidden context.
Click actions are sampled on a bounded regular grid, not exhaustive.

Compare fresh policies under a 40-action cap on each public game:
```sh
python -m benchmark.sdk_evaluation --game ls20 --game ft09 --budget 40 --policy random --policy adaptive --policy frontier --output results/sdk_run.json
```

Record unique raw observations, changed steps, observed level completion
when exposed by the SDK, and terminal win. Coverage is not game success.
This is an exploratory public-game comparison, not an official scorecard
or statistical generalization claim. No result is asserted before CI.
