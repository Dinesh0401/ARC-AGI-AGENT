"""Optional SDK-backed evaluation. No local mock is substituted for an SDK game."""
import argparse
import json
from pathlib import Path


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
                "status": getattr(obs, "state", None)}
    frame = data.get("frame", data.get("grid"))
    if frame is None:
        raise ValueError("observation has no grid")
    data["frame"] = frame.tolist() if hasattr(frame, "tolist") else frame
    data["available_actions"] = [normalize_action_name(a)
                                 for a in data.get("available_actions", [])]
    status = data.get("status", data.get("state", "NOT_FINISHED"))
    data["status"] = getattr(status, "name", str(status).split(".")[-1])
    return data


def run_sdk_game(agent, env, encode_action, budget):
    if budget < 1:
        raise ValueError("budget must be positive")
    obs = normalize_observation(env.reset())
    agent.on_episode_start()
    frames = [obs]
    actions = []
    termination = "budget_exhausted"
    for _ in range(budget):
        if obs["status"] in ("WIN", "GAME_OVER"):
            break
        action = agent.choose_action(frames, obs)
        name = action[0] if isinstance(action, tuple) else action
        if name not in obs["available_actions"]:
            termination = "invalid_agent_action"
            break
        encoded, data = encode_action(action)
        nxt = normalize_observation(env.step(encoded, data=data))
        reward = float(nxt.get("reward", 0))
        agent.record_step(obs, action, reward, nxt["status"], frame=nxt["frame"])
        actions.append(action)
        obs = nxt
        frames.append(obs)
    if obs["status"] in ("WIN", "GAME_OVER"):
        termination = "sdk_terminal"
    agent.on_episode_end()
    return {"status": obs["status"], "steps": len(actions), "actions": actions,
            "termination": termination, "sdk_win": obs["status"] == "WIN"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", action="append", required=True)
    parser.add_argument("--budget", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        import arc_agi
        from arcengine import GameAction
    except ImportError as exc:
        raise SystemExit("Install the optional ARC SDK before running this evaluator.") from exc
    from agents.cognitive_agent import CognitiveAgent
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
    for game in args.game:
        agent = CognitiveAgent(seed=args.seed, trace_file=None, adaptive_planning=args.adaptive)
        env = arcade.make(game, render_mode=None)
        rows.append({"game": game, **run_sdk_game(agent, env, encode, args.budget)})
    report = {"source": "arc_sdk", "official_arc_score": False,
              "note": "SDK terminal outcomes; not an official aggregate scorecard.",
              "budget": args.budget, "seed": args.seed, "games": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
