"""Mock churn-model evaluation: the candidate is better overall but worse on the 'enterprise' slice,
and 'tenure_months' in production has shifted from the training data."""
import json, random
rng = random.Random(11)
rows = []
for seg, n, b_acc, c_acc in [("self-serve", 1400, 0.82, 0.87), ("smb", 700, 0.80, 0.84), ("enterprise", 260, 0.88, 0.79), ("partner", 30, 0.75, 0.60)]:
    for _ in range(n):
        label = int(rng.random() < 0.3)
        rows.append({"segment": seg, "label": label,
                     "baseline": label if rng.random() < b_acc else 1 - label,
                     "candidate": label if rng.random() < c_acc else 1 - label})
train = {"tenure_months": [rng.gauss(24, 8) for _ in range(3000)], "seats": [rng.gauss(40, 15) for _ in range(3000)]}
prod = {"tenure_months": [rng.gauss(14, 7) for _ in range(800)], "seats": [rng.gauss(41, 15) for _ in range(800)]}
json.dump({"rows": rows, "train": train, "prod": prod,
           "guardrails": [{"name": "churner recall", "min": 0.75, "positive": 1}]}, open("data/eval.json", "w"))
