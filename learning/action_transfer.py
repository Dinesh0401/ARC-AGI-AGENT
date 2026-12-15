"""Controlled action-semantics transfer, not the full cognitive agent."""
from collections import Counter
from environment.navigation_task import NavigationTask
from environment.maze_task import shortest_route
import random


class ActionEvidence:
    """Count observed displacements; ignore blocked/no-motion transitions."""
    def __init__(self):
        self.counts = {}
        self.revisions = 0

    def observe(self, action, before, after, revise=False):
        delta = (after[0] - before[0], after[1] - before[1])
        if abs(delta[0]) + abs(delta[1]) == 1:
            prior = self.reliable_mapping().get(action)
            if revise and prior is not None and prior != delta:
                # A deterministic unit displacement contradicts a transferred rule.
                self.counts.pop(action, None)
                self.revisions += 1
            self.counts.setdefault(action, Counter())[delta] += 1

    def observe_deterministic(self, action, before, after, size, walls=()):
        """Invalidate an action on any contradictory transition, even zero motion."""
        prior = self.reliable_mapping().get(action)
        if prior is not None:
            candidate = (before[0] + prior[0], before[1] + prior[1])
            expected = candidate if all(0 <= i < size for i in candidate) and candidate not in walls else before
            if expected != after:
                self.counts.pop(action, None)
                self.revisions += 1
        self.observe(action, before, after, revise=True)

    def reliable_mapping(self, minimum=2, threshold=0.8):
        result = {}
        for action, evidence in self.counts.items():
            delta, count = evidence.most_common(1)[0]
            if count >= minimum and count / evidence.total() >= threshold:
                result[action] = delta
        return result

    def copy(self):
        other = ActionEvidence()
        other.counts = {a: c.copy() for a, c in self.counts.items()}
        return other


class HiddenActionTask(NavigationTask):
    game_id = "synthetic_hidden_action_v1"

    def __init__(self, seed, mapping_seed, size=5, max_steps=20):
        names = list(NavigationTask.ACTIONS)
        deltas = list(NavigationTask.ACTIONS.values())
        random.Random(mapping_seed).shuffle(deltas)
        self.ACTIONS = dict(zip(names, deltas))
        super().__init__(seed, size, max_steps)


def positions(obs):
    points = {v: (r, c) for r, row in enumerate(obs["frame"]) for c, v in enumerate(row) if v in (1, 2, 3)}
    if 3 in points:
        return points[3], points[3]
    return points[1], points[2]


def run_episode(env, evidence, rng, use_plans=True, revise=False):
    obs = env.reset()
    attempts = Counter()
    while not obs["done"]:
        before, goal = positions(obs)
        actions = obs["available_actions"]
        known = evidence.reliable_mapping()
        route = shortest_route(before, goal, len(obs["frame"]), set(), known) if use_plans else None
        if route:
            action = route[0]
        else:
            # Explore the least observed action; tie-break locally and reproducibly.
            counts = {a: attempts[(before, a)] if revise else evidence.counts.get(a, Counter()).total() for a in actions}
            smallest = min(counts.values())
            action = rng.choice([a for a in actions if counts[a] == smallest])
        attempts[(before, action)] += 1
        obs, _, _, _ = env.step(action)
        after, _ = positions(obs)
        if revise:
            evidence.observe_deterministic(action, before, after, len(obs['frame']))
        else:
            evidence.observe(action, before, after)
    return {"win": env.status == "WIN", "steps": env.current_step}


def run_transfer_experiment(train=20, test=30, mapping_seed=7, evaluation_seed=1000):
    if train < 1 or test < 1 or evaluation_seed < train:
        raise ValueError("positive counts and disjoint nonnegative train/test seeds required")
    learned = ActionEvidence()
    for seed in range(train):
        run_episode(HiddenActionTask(seed, mapping_seed), learned, random.Random(seed), use_plans=False)
    rows = []
    for seed in range(evaluation_seed, evaluation_seed + test):
        for name in ("cold_start", "transfer", "changed_mapping", "adaptive_shift"):
            evidence = ActionEvidence() if name == "cold_start" else learned.copy()
            family = mapping_seed + 1 if name in ("changed_mapping", "adaptive_shift") else mapping_seed
            result = run_episode(HiddenActionTask(seed, family), evidence, random.Random(seed), revise=name == "adaptive_shift")
            rows.append({"seed": seed, "policy": name, **result})
    summary = {}
    for name in ("cold_start", "transfer", "changed_mapping", "adaptive_shift"):
        group = [row for row in rows if row["policy"] == name]
        summary[name] = {"wins": sum(row["win"] for row in group), "episodes": test,
                         "mean_steps": sum(row["steps"] for row in group) / test}
    return {"task": HiddenActionTask.game_id, "official_arc_score": False,
            "config": {"train": train, "test": test, "mapping_seed": mapping_seed, "evaluation_seed": evaluation_seed},
            "learned_mapping": learned.reliable_mapping(), "summary": summary, "episodes": rows}
