"""Seed-matched random and shortest-path controls for a synthetic grid task."""
import argparse
import json
import math
import random
from pathlib import Path

from environment.navigation_task import NavigationTask
from environment.maze_task import MazeTask, maze_oracle
from analysis.failure_diagnosis import diagnose_episode
from analysis.paired_evaluation import paired_win_difference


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


def run_benchmark(episodes=100, seed=42, size=5, max_steps=20, include_cognitive=False, walls=0, include_enhanced=False):
    if episodes < 1 or size < 2 or max_steps < 2 * (size - 1):
        raise ValueError("positive episodes, size >= 2, and budget >= grid diameter required")
    policies = ("random", "shortest_path", "cognitive") if include_cognitive else ("random", "shortest_path")
    if include_enhanced:
        if seed < 20:
            raise ValueError('enhanced experiment requires test seeds >= 20')
        from learning.navigation_memory import train_navigation_memory
        prior = train_navigation_memory()
        policies = policies + ('adaptive_cognitive', 'navigation_specialist')
    rows = []
    for episode_seed in range(seed, seed + episodes):
        for policy in policies:
            env = (MazeTask(episode_seed, size, max_steps, walls) if walls else
                   NavigationTask(episode_seed, size, max_steps))
            rng = random.Random(episode_seed)
            obs = env.reset()
            frames = [obs]
            agent = None
            if policy in ("cognitive", "adaptive_cognitive", "navigation_specialist"):
                from agents.cognitive_agent import CognitiveAgent
                agent = CognitiveAgent(seed=episode_seed, trace_file=None,
                                       adaptive_planning=policy == 'adaptive_cognitive',
                                       navigation_prior=prior if policy == 'navigation_specialist' else None)
                agent.on_episode_start()
            while not obs["done"]:
                if agent is not None:
                    action = agent.choose_action(frames, obs)
                elif policy == "random":
                    action = rng.choice(obs["available_actions"])
                else:
                    action = maze_oracle(obs) if walls else shortest_path_action(obs)
                previous = obs
                obs, reward, _, info = env.step(action)
                frames.append(obs)
                if agent is not None:
                    agent.record_step(previous, action, reward, info["status"],
                                      diff_cells=info["diff_cells"], frame=obs["frame"], info=info)
            if agent is not None:
                agent.on_episode_end()
            rows.append({"seed": episode_seed, "policy": policy, "win": obs["status"] == "WIN",
                         "steps": env.current_step, "optimal_steps": env.optimal_steps,
                         "invalid_actions": env.invalid_actions,
                         "diagnosis": diagnose_episode(obs['status'], env.current_step, max_steps, env.invalid_actions)})
    summary = {}
    for policy in policies:
        group = [row for row in rows if row["policy"] == policy]
        wins = sum(row["win"] for row in group)
        diagnoses = {}
        for row in group:
            code = row["diagnosis"]["termination"]
            diagnoses[code] = diagnoses.get(code, 0) + 1
        summary[policy] = {"wins": wins, "episodes": episodes, "win_rate": wins / episodes,
                           "wilson_95": wilson_interval(wins, episodes),
                           "termination_counts": diagnoses,
                           "mean_steps": sum(row["steps"] for row in group) / episodes,
                           "mean_efficiency": sum(row["optimal_steps"] / row["steps"]
                                                  if row["win"] else 0 for row in group) / episodes}
    return {"task": MazeTask.game_id if walls else NavigationTask.game_id, "official_arc_score": False,
            "config": {"episodes": episodes, "seed": seed, "size": size, "max_steps": max_steps, "include_cognitive": include_cognitive, "walls": walls, "include_enhanced": include_enhanced},
            "summary": summary, "episodes": rows,
            "paired_cognitive_vs_random": paired_win_difference(rows, "cognitive", "random") if include_cognitive else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--include-cognitive", action="store_true")
    parser.add_argument("--walls", type=int, default=0)
    parser.add_argument("--include-enhanced", action="store_true")
    args = parser.parse_args()
    report = run_benchmark(args.episodes, args.seed, args.size, args.max_steps, args.include_cognitive, args.walls, args.include_enhanced)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
