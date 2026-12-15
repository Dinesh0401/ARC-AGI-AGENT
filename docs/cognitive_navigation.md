# Cognitive navigation integration

`python -m benchmark.navigation_benchmark --episodes 10 --include-cognitive --output results/cognitive_navigation.json`

The optional third policy uses the real CognitiveAgent, not the shortest-path control. Each episode uses a fresh agent and task. CognitiveAgent.reset rebuilds the blackboard and all subagents to prevent cross-episode state leakage. Trace output can be disabled for benchmarks.

This integration has not yet been executed against the complete repository. The cognitive policy is not guaranteed to solve the task; no cognitive performance result is asserted. 
