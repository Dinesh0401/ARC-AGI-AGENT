# Contextual action-effect exploration

Validated PR #3: 146 tests passed. Six FT09 episodes executed 600 actions, with zero completed levels. Average raw unique observations were 16.5 random, 2 object-guarded and 9 progressive. This does not establish a game-solving improvement.

The new effect-guided policy estimates observed final-frame change frequency by clicked color or discrete action, with a smoothed estimate and exploration bonus. It penalizes repeated state-action pairs and samples additional visible coordinates. No game-specific rules or hidden state are used. A final-frame proxy is reported separately from raw frame stacks; if the SDK exposes layers rather than temporal frames, the last slice is only a heuristic. A changed frame is not necessarily useful progress. Compare FT09 and LS20, random/progressive/effect-guided, two policy seeds, 100 actions per episode. No new result is claimed before CI.
