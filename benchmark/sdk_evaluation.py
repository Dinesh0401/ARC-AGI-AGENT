"""Optional SDK-backed evaluation. No local mock is substituted for an SDK game."""
import argparse
import sys
import json
import numpy as np
from numbers import Integral
from pathlib import Path
from collections import Counter
from agents.frontier_agent import observation_key, candidate_actions
from integration.observation import normalize_frame
from agents.effect_guided_agent import final_key


def normalize_action_name(action):
    name = getattr(action, "name", str(action).split(".")[-1])
    if name.isdigit():
        number = int(name)
        if number == 0:
            return "RESET"
        if 1 <= number <= 7:
            return f"ACTION{number}"
    return name


def normalize_observation(obs):
    if obs is None:
        raise RuntimeError("SDK returned no observation")
    if isinstance(obs, dict):
        data = dict(obs)
    else:
        data = {"frame": getattr(obs, "frame", None),
                "available_actions": getattr(obs, "available_actions", []),
                "status": getattr(obs, "state", None),
                "levels_completed": getattr(obs, "levels_completed", None)}
    frame = data.get("frame", data.get("grid"))
    if frame is None:
        raise ValueError("observation has no grid")
    data["frame"] = normalize_frame(frame)
    data["grid_shape"] = list(np.asarray(data["frame"]).shape[-2:])
    if data.get("levels_completed") is not None:
        data["levels_completed"] = int(data["levels_completed"])
    data["available_actions"] = [normalize_action_name(a)
                                 for a in data.get("available_actions", [])]
    status = data.get("status", data.get("state", "NOT_FINISHED"))
    data["status"] = getattr(status, "name", str(status).split(".")[-1])
    return data


def valid_sdk_action(action, obs):
    available = obs["available_actions"]
    if isinstance(action, str):
        return action in available and action not in ("RESET", "ACTION6")
    if not isinstance(action, tuple) or len(action) != 3:
        return False
    name, x, y = action
    if name != "ACTION6" or name not in available:
        return False
    if any(isinstance(v, bool) or not isinstance(v, Integral) for v in (x, y)):
        return False
    h, w = obs["grid_shape"]
    return 0 <= x < w and 0 <= y < h


def run_sdk_game(agent, env, encode_action, budget, capture_replay=False):
    if budget < 1:
        raise ValueError("budget must be positive")
    obs = normalize_observation(env.reset())
    agent.on_episode_start()
    from analysis.episode_replay import EpisodeReplay
    replay = EpisodeReplay(obs) if capture_replay else None
    frames = [obs]
    actions = []
    visits = Counter({observation_key(obs): 1})
    final_visits = Counter({final_key(obs): 1})
    transitions = []
    termination = "budget_exhausted"
    for _ in range(budget):
        if obs["status"] in ("WIN", "GAME_OVER"):
            break
        action = agent.choose_action(frames, obs)
        if not valid_sdk_action(action, obs):
            termination = "invalid_agent_action"
            break
        if isinstance(action, tuple):
            action = (action[0], int(action[1]), int(action[2]))
        encoded, data = encode_action(action)
        nxt = normalize_observation(env.step(encoded, data=data))
        reward = float(nxt.get("reward", 0))
        agent.record_step(obs, action, reward, nxt["status"], frame=nxt["frame"],
                          info={"levels_completed": nxt.get("levels_completed")})
        before_key, after_key = observation_key(obs), observation_key(nxt)
        visits[after_key] += 1
        stable_before, stable_after = final_key(obs), final_key(nxt)
        final_visits[stable_after] += 1
        transitions.append({"action": action, "changed": before_key != after_key,
                            "new_state": visits[after_key] == 1,
                            "final_frame_changed": stable_before != stable_after,
                            "levels_completed": nxt.get("levels_completed")})
        if replay is not None:
            replay.append(action,nxt)
        actions.append(action)
        obs = nxt
        frames.append(obs)
    if obs["status"] in ("WIN", "GAME_OVER"):
        termination = "sdk_terminal"
    agent.on_episode_end()
    result = {"status": obs["status"], "steps": len(actions), "actions": actions,
            "termination": termination, "sdk_win": obs["status"] == "WIN",
            "unique_observations": len(visits), "changed_steps": sum(t["changed"] for t in transitions),
            "levels_completed": obs.get("levels_completed"), "transitions": transitions,
            "unique_final_frames": len(final_visits),
            "final_frame_changed_steps": sum(t["final_frame_changed"] for t in transitions)}
    if replay is not None:
        result["replay"] = replay.export()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", action="append", required=True)
    parser.add_argument("--budget", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeat-seed", type=int, action="append", default=[])
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--policy", action="append", choices=["random", "cognitive", "adaptive", "frontier", "guarded", "object_guarded", "progressive", "effect_guided", "progress_guided"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replay-output",type=Path)
    args = parser.parse_args()
    try:
        import arc_agi
        from arcengine import GameAction
    except ImportError as exc:
        raise SystemExit("Install the optional ARC SDK before running this evaluator.") from exc
    from agents.cognitive_agent import CognitiveAgent
    from agents.random_agent import RandomAgent
    from agents.frontier_agent import FrontierAgent
    from agents.guarded_cognitive import GuardedCognitiveAgent
    from agents.progressive_frontier import ProgressiveFrontierAgent
    from agents.effect_guided_agent import EffectGuidedAgent
    from agents.progress_guided_agent import ProgressGuidedAgent
    # Avoid printing SDK informational messages that can contain anonymous keys.
    import logging
    logging.getLogger("arc_agi").setLevel(logging.WARNING)
    arcade = arc_agi.Arcade()
    def encode(action):
        if isinstance(action, tuple):
            name, x, y = action
            return getattr(GameAction, name), {"x": x, "y": y}
        return getattr(GameAction, action), None
    rows = []
    replays = []
    errors = 0
    policies = args.policy or (["adaptive"] if args.adaptive else ["cognitive"])
    seeds = list(dict.fromkeys([args.seed] + args.repeat_seed))
    for game in args.game:
        for policy in policies:
            for seed in seeds:
                if policy == "progress_guided":
                    agent = ProgressGuidedAgent(seed=seed)
                elif policy == "effect_guided":
                    agent = EffectGuidedAgent(seed=seed)
                elif policy == "progressive":
                    agent = ProgressiveFrontierAgent(seed=seed)
                elif policy == "frontier":
                    agent = FrontierAgent(seed=seed)
                elif policy in ("guarded", "object_guarded"):
                    agent = GuardedCognitiveAgent(seed=seed, object_clicks=policy == "object_guarded")
                elif policy == "random":
                    agent = RandomAgent(seed=seed)
                else:
                    agent = CognitiveAgent(seed=seed, trace_file=None, adaptive_planning=policy == "adaptive")
                try:
                    env = arcade.make(game, render_mode=None)
                    outcome = run_sdk_game(agent, env, encode, args.budget, capture_replay=args.replay_output is not None)
                    if args.replay_output is not None:
                        replays.append({"game":game,"policy":policy,"seed":seed,"replay":outcome.pop("replay")})
                    rows.append({"game": game, "policy": policy, "seed": seed, **outcome})
                except Exception as exc:
                    # Keep completed runs, avoid logging credentials embedded in exception messages.
                    errors += 1
                    rows.append({"game": game, "policy": policy, "seed": seed, "termination": "runtime_error",
                                 "error_type": type(exc).__name__, "sdk_win": None})
    report = {"source": "arc_sdk", "official_arc_score": False,
              "note": "SDK terminal outcomes; not an official aggregate scorecard.",
              "budget": args.budget, "seed": args.seed, "seeds": seeds, "runtime_errors": errors, "games": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.replay_output is not None:
        args.replay_output.parent.mkdir(parents=True,exist_ok=True)
        args.replay_output.write_text(json.dumps({"source":"arc_sdk","episodes":replays},separators=(",",":")),encoding="utf-8")
    print(json.dumps(report, indent=2))
    if errors:
        sys.exit(1)

if __name__ == "__main__":
    main()
