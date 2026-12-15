# Progress-guided action learning and observation replay

PR #4, head b2fff45, passed 150 tests and executed 1,200 SDK actions. FT09 seed 43 effect-guided completed one level; no full game was solved. The SDK's final-frame slice is only an observation proxy.

The new progress-guided policy assigns decayed credit to recent visible action contexts when the SDK's levels_completed increases. This is a heuristic temporal attribution, not causal evidence. Missing level counts do not grant credit. Before the first level increase, its bonus is zero.

The next comparison uses 150 actions per run on FT09 with policy seeds 42, 43, 44, comparing random, effect-guided, and progress-guided. The same policy seeds do not guarantee controlled environment randomness. Seed 44 is new; this is still exploratory, not an independent confirmatory benchmark.

The SDK is pinned to the previously executed version 0.9.10. The optional replay file stores deduplicated observed final-frame grids with content hashes and ordered actions, not hidden state or counterfactual trajectories. It may be opened locally:

    streamlit run replay_dashboard.py

Download sdk-outcomes from GitHub Actions and upload sdk_replay.json. View previous and current frames, action, status and level count, and export the timeline. Frame hashes detect corruption, not authenticity. The replay viewer uses an illustrative color palette. No performance improvement is claimed before the new experiment completes.
