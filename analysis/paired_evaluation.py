"""Paired bootstrap intervals on matched synthetic task outcomes."""
import random


def paired_win_difference(rows, candidate, baseline, samples=2000, seed=42):
    if samples < 1 or candidate == baseline:
        raise ValueError("require positive samples and distinct policies")
    outcomes = {candidate: {}, baseline: {}}
    for row in rows:
        policy = row["policy"]
        if policy not in outcomes:
            continue
        key = row["seed"]
        if key in outcomes[policy]:
            raise ValueError("duplicate policy/seed pair")
        outcomes[policy][key] = int(bool(row["win"]))
    a, b = outcomes[candidate], outcomes[baseline]
    if not a or a.keys() != b.keys():
        raise ValueError("require identical nonempty seed sets")
    deltas = [a[k] - b[k] for k in sorted(a)]
    rng = random.Random(seed)
    n = len(deltas)
    draws = sorted(sum(rng.choices(deltas, k=n)) / n for _ in range(samples))
    return {"matched_tasks": n, "difference": sum(deltas) / n,
            "candidate_only_wins": deltas.count(1), "baseline_only_wins": deltas.count(-1),
            "bootstrap_95": [draws[int(.025 * (samples - 1))], draws[int(.975 * (samples - 1))]],
            "resamples": samples, "bootstrap_seed": seed}
