# Extended research experiments

All experiments use synthetic tasks, not official ARC-AGI scores.

- `python -m benchmark.navigation_benchmark --episodes 20 --seed 2000 --walls 5 --include-cognitive`: randomly generated, rejection-sampled solvable obstacle mazes. BFS is an oracle that knows movement semantics.
- `python -m benchmark.transfer_benchmark --train 20 --test 30`: a separate action-learning policy infers displacement from successful observed movements and uses learned actions to plan. Compare cold start, same-family transfer and a changed mapping stress condition. The changed mapping is generated from a different mapping seed and can coincidentally equal the original permutation. Transfer is not yet integrated into CognitiveAgent.
- Paired bootstrap intervals describe matched seed-level differences between cognitive and random completion rates. Small samples and potentially duplicate layouts limit interpretation.

The exploration fix counts arrivals and uses a consistent state hash for recent-state detection. CI runs regression tests and exports experiment JSON. No new experiment result is claimed before CI finishes.

## Results viewer

Run `streamlit run research_dashboard.py` and upload a CI JSON artifact. Display summaries are recomputed from episode records; filters and CSV export support inspection. This is a local viewer, not a deployed application.
