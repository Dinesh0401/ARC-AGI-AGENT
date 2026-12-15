"""Validate benchmark episode rows and compute display metrics from observations."""
import math

def summarize_report(report):
    if report.get("official_arc_score") is not False:
        raise ValueError("expected a synthetic research report")
    rows = report.get("episodes")
    if not isinstance(rows, list) or not rows:
        raise ValueError("missing episode records")
    groups = {}
    seen = set()
    for row in rows:
        policy, seed, win, steps = (row.get(k) for k in ("policy", "seed", "win", "steps"))
        if not isinstance(policy, str) or not policy or type(seed) is not int or type(win) is not bool or type(steps) is not int or steps < 1:
            raise ValueError("invalid episode record")
        key = (policy, seed)
        if key in seen:
            raise ValueError("duplicate policy and seed")
        seen.add(key)
        groups.setdefault(policy, []).append(row)
    return [{"policy": policy, "episodes": len(group), "wins": sum(r["win"] for r in group),
             "win_rate": sum(r["win"] for r in group) / len(group),
             "mean_steps": sum(r["steps"] for r in group) / len(group)}
            for policy, group in sorted(groups.items())]
