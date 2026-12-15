"""Seed-matched random and shortest-path controls for a synthetic grid task."""
import argparse
import json
import math
import random
from pathlib import Path

from environment.navigation_task import NavigationTask


def shortest_path_action(obs):
    positions = {value: (r, c) for r, row in enumerate(obs["frame"])
                 for c, value in enumerate(row) if value in (1, 2)}
    r, c = positions[1]
    gr, gc = positions[2]
    if r != gr:
        return "ACTION3" if r < gr else "ACTION1"
    return "ACTION2" if c < gc else "ACTION4"


def wilson_interval(wins, total):
    if total < 1 or not 0 <= wins <= total:
        raise ValueError("require 0 <= wins <= total and total > 0")
    z = 1.959963984540054
    p = wins / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total**2)) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def run_benchmark(episodes=100, seed=42, size=5, max_steps=20):
    if episodes < 1 or size < 2 or max_steps < 2 * (size - 1):
        raise ValueError("positive episodes, size >= 2, and budget >= grid diameter required")
    rows = []
    for episode_seed in range(seed, seed + episodes):
        for policy in ("random", "shortest_path"):
            env = NavigationTask(episode_seed, size, max_steps)
            rng = random.Random(episode_seed)
            obs = env.reset()
            while not obs["done"]:
                action = (rng.choice(obs["available_actions"]) if policy == "random"
                          else shortest_path_action(obs))
                obs, _, _, _ = env.step(action)
            rows.append({"seed": episode_seed, "policy": policy, "win": obs["status"] == "WIN",
                         "steps": env.current_step, "optimal_steps": env.optimal_steps,
                         "invalid_actions": env.invalid_actions})
    summary = {}
    for policy in ("random", "shortest_path"):
        group = [row for row in rows if row["policy"] == policy]
        wins = sum(row["win"] for row in group)
        summary[policy] = {"wins": wins, "episodes": episodes, "win_rate": wins / episodes,
                           "wilson_95": wilson_interval(wins, episodes),
                           "mean_steps": sum(row["steps"] for row in group) / episodes,
                           "mean_efficiency": sum(row["optimal_steps"] / row["steps"]
                                                  if row["win"] else 0 for row in group) / episodes}
    return {"task": NavigationTask.game_id, "official_arc_score": False,
            "config": {"episodes": episodes, "seed": seed, "size": size, "max_steps": max_steps},
            "summary": summary, "episodes": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run_benchmark(args.episodes, args.seed, args.size, args.max_steps)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
