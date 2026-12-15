"""Observed binary prediction reliability (not a calibrated probability model)."""
import math

class CalibrationMonitor:
    def __init__(self):
        self.observations = []

    def observe(self, confidence, correct):
        confidence = float(confidence)
        if not math.isfinite(confidence) or not 0 <= confidence <= 1 or type(correct) is not bool:
            raise ValueError("invalid confidence or outcome")
        self.observations.append((confidence, correct))

    def summary(self, bins=5):
        if bins < 1:
            raise ValueError("bins must be positive")
        n = len(self.observations)
        groups = [[] for _ in range(bins)]
        for p, y in self.observations:
            groups[min(bins-1, int(p*bins))].append((p, y))
        rows = []
        ece = 0.0
        for i, group in enumerate(groups):
            if not group:
                continue
            avg = sum(p for p, _ in group) / len(group)
            acc = sum(y for _, y in group) / len(group)
            ece += len(group) / n * abs(avg-acc)
            rows.append({"lower": i/bins, "upper": (i+1)/bins, "n": len(group),
                         "confidence": avg, "accuracy": acc})
        return {"n": n, "brier": sum((p-y)**2 for p,y in self.observations)/n if n else None,
                "ece": ece if n else None, "bins": rows}
