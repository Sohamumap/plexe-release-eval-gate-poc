# Release gate for prompt-built ML models

**An independent proof of concept for Plexe, built by Soham Umap ([Narrator Systems](https://narrator.systems)).**

> I am not affiliated with Plexe. I read your public site and launch post, worked out a problem I think you are likely to face as you grow, and built a small working answer to it. Everything here runs on made-up sample data. Nothing comes from your systems.

## What I understand you do

Plexe builds production machine learning models from a plain-language prompt.

## The problem I think you face

When anyone can build a model from a prompt, the risky moment moves to the swap: replacing the model in production with a new one. An overall metric that goes up can hide a customer segment that got much worse, a model can be scored on data that no longer looks like production, and the user's own constraints from the prompt ('don't miss churners') are easy to lose. Users who aren't ML engineers won't catch any of that themselves.

## What this proof of concept does

- Compares candidate and baseline accuracy per slice, with a confidence check, and ignores slices too small to judge.
- Measures drift between training data and recent production inputs with PSI per feature.
- Checks guardrails taken from the prompt, such as minimum recall on the positive class.
- Returns ship, review or block with every reason in plain words.

## How it works

```mermaid
flowchart TD
    C[Candidate model] --> E[Score eval set with baseline and candidate]
    E --> S[Accuracy per slice]
    S --> SR{Enough rows and a real drop?}
    SR -->|yes| B[Block: name the slice]
    T[Training data] --> P[PSI per feature vs production inputs]
    PR[Recent production inputs] --> P
    P --> PV{PSI}
    PV -->|>= 0.25| B
    PV -->|0.1 to 0.25| RV[Review]
    G[Guardrails from the prompt] --> GV{Met?}
    E --> GV
    GV -->|no| B
    SR -->|no| OK[Ship if nothing else fires]
    B --> R[Decision with reasons]
    RV --> R
    OK --> R
```

## Architecture

```mermaid
flowchart LR
    PROMPT[User prompt] --> BUILD[Model builder agents]
    BUILD --> CAND[Candidate model]
    PROD[(Production model + logged inputs)] --> GATE[gate.decide]
    CAND --> GATE
    GATE -->|ship| DEPLOY[Deploy]
    GATE -->|review / block| USER[Explain to the user]
```

## Run it

Needs Python 3.10 or newer. No other packages are needed except `pytest` for the tests.

```bash
python3 demo.py          # runs the end-to-end demo on the sample data
python3 -m pytest -q     # runs the tests (5 passed)
```

## Demo output

```text
overall accuracy: baseline 0.823 -> candidate 0.852
  enterprise  n=  260 0.915 -> 0.742  REGRESSED
  partner     n=   30 0.667 -> 0.733  too few rows to judge
  self-serve  n= 1400 0.82 -> 0.875  
  smb         n=  700 0.801 -> 0.851  
drift (PSI): {'tenure_months': 1.775, 'seats': 0.029}

DECISION: BLOCK
  - slice enterprise drops 0.915 -> 0.742 (n=260)
  - feature tenure_months drifted a lot (PSI 1.775); retrain on recent data
```

## What's in the repo

| File | What it does |
|---|---|
| `gate.py` | Slice comparison, PSI drift and guardrails |
| `data/make_eval.py` | Mock churn-model evaluation with a hidden slice regression and drift |
| `demo.py` | Runs the gate and prints the decision |
| `tests/` | PSI behaviour, slice regression, small slices and the clean case |

## What I inferred, and the limits

I inferred this from Plexe's public description of building ML models from a prompt. I don't know how you evaluate or deploy models today; the data is generated, and the thresholds (2 points per slice, PSI 0.1 and 0.25) are common defaults rather than tuned ones.

This is a starting point, sized to show the approach in an afternoon's read, not a finished product. In a real engagement I would build it against your actual stack, data and edge cases.

## Work with me

I'm Soham Umap, founder of [Narrator Systems](https://narrator.systems). I build practical AI agents and automation, and I'd be glad to take this further with your team, whether that means hardening this idea, building something adjacent, or a written review of where your product could improve.

- Website: [narrator.systems](https://narrator.systems)
- GitHub: [@Sohamumap](https://github.com/Sohamumap)
