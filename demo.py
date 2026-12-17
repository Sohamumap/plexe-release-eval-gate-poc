import json
from gate import decide
d = json.load(open("data/eval.json"))
r = decide(d["rows"], d["train"], d["prod"], "segment", d["guardrails"])
print(f"overall accuracy: baseline {r['overall'][0]} -> candidate {r['overall'][1]}")
for s in r["slices"]:
    tag = "REGRESSED" if s["regressed"] else ("too few rows to judge" if s["too_small"] else "")
    print(f"  {s['slice']:11} n={s['n']:5} {s['baseline']} -> {s['candidate']}  {tag}")
print("drift (PSI):", r["drift"])
print(f"\nDECISION: {r['decision'].upper()}")
for why in r["reasons"]:
    print("  -", why)
