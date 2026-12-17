"""A release gate for a model built from a prompt, before it replaces the one in production.

An overall metric that goes up can hide a slice that got worse, and a model trained on last month's
data can be evaluated on data that no longer looks like production. The gate:
1. compares candidate and baseline accuracy per slice, with a bootstrap-free normal-approximation
   interval on the difference, and blocks if any slice with enough rows drops beyond tolerance;
2. measures drift between the training data and recent production inputs with the population
   stability index (PSI) per feature, and warns or blocks above common thresholds;
3. checks guardrails the user stated in the prompt (e.g. minimum recall on the positive class);
4. returns a decision (ship / review / block) with every reason."""
import math


def accuracy(rows, key):
    return sum(r[key] == r["label"] for r in rows) / len(rows)


def recall(rows, key, positive=1):
    pos = [r for r in rows if r["label"] == positive]
    return sum(r[key] == positive for r in pos) / len(pos) if pos else 1.0


def slice_check(rows, slice_key, min_rows=50, tolerance=0.02):
    out = []
    for s in sorted({r[slice_key] for r in rows}):
        part = [r for r in rows if r[slice_key] == s]
        b, c = accuracy(part, "baseline"), accuracy(part, "candidate")
        se = math.sqrt((b * (1 - b) + c * (1 - c)) / len(part))
        delta = c - b
        bad = len(part) >= min_rows and delta < -tolerance and delta + 1.96 * se < 0
        out.append({"slice": s, "n": len(part), "baseline": round(b, 3), "candidate": round(c, 3),
                    "delta": round(delta, 3), "regressed": bad, "too_small": len(part) < min_rows})
    return out


def psi(expected, actual, bins=10):
    lo, hi = min(expected), max(expected)
    edges = [lo + (hi - lo) * i / bins for i in range(1, bins)]
    def dist(xs):
        counts = [0] * bins
        for x in xs:
            counts[sum(x > e for e in edges)] += 1
        return [max(c / len(xs), 1e-4) for c in counts]
    e, a = dist(expected), dist(actual)
    return sum((ai - ei) * math.log(ai / ei) for ei, ai in zip(e, a))


def decide(rows, train, prod, slice_key, guardrails):
    reasons, decision = [], "ship"
    slices = slice_check(rows, slice_key)
    overall = (accuracy(rows, "baseline"), accuracy(rows, "candidate"))
    for s in slices:
        if s["regressed"]:
            decision = "block"; reasons.append(f"slice {s['slice']} drops {s['baseline']} -> {s['candidate']} (n={s['n']})")
    drift = {f: round(psi(train[f], prod[f]), 3) for f in train}
    for f, v in drift.items():
        if v >= 0.25:
            decision = "block"; reasons.append(f"feature {f} drifted a lot (PSI {v}); retrain on recent data")
        elif v >= 0.1 and decision == "ship":
            decision = "review"; reasons.append(f"feature {f} drifting (PSI {v})")
        elif v >= 0.1:
            reasons.append(f"feature {f} drifting (PSI {v})")
    for g in guardrails:
        val = recall(rows, "candidate", g.get("positive", 1))
        if val < g["min"]:
            decision = "block"; reasons.append(f"{g['name']}: recall {val:.3f} below {g['min']}")
    return {"decision": decision, "overall": tuple(round(x, 3) for x in overall), "slices": slices, "drift": drift, "reasons": reasons}
