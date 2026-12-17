import json, random
from gate import psi, slice_check, decide

D = json.load(open("data/eval.json"))

def test_psi_small_for_same_distribution():
    rng = random.Random(1)
    a = [rng.gauss(0, 1) for _ in range(4000)]; b = [rng.gauss(0, 1) for _ in range(4000)]
    assert psi(a, b) < 0.05

def test_psi_large_for_shift():
    rng = random.Random(1)
    assert psi([rng.gauss(0, 1) for _ in range(4000)], [rng.gauss(1.5, 1) for _ in range(4000)]) > 0.25

def test_enterprise_regression_found_and_small_slice_not_judged():
    s = {x["slice"]: x for x in slice_check(D["rows"], "segment")}
    assert s["enterprise"]["regressed"] and not s["self-serve"]["regressed"]
    assert s["partner"]["too_small"] and not s["partner"]["regressed"]

def test_block_even_though_overall_improves():
    r = decide(D["rows"], D["train"], D["prod"], "segment", D["guardrails"])
    assert r["overall"][1] > r["overall"][0] and r["decision"] == "block"
    assert any("tenure_months" in x for x in r["reasons"])

def test_ship_when_clean():
    rows = [{"segment": "a", "label": i % 2, "baseline": i % 2, "candidate": i % 2} for i in range(200)]
    same = {"x": [i / 100 for i in range(1000)]}
    assert decide(rows, same, same, "segment", [])["decision"] == "ship"
