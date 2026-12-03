# Muse predicted risk

Briefly, Muse and the trained models each give a probability of death within 730 days after day 30. This compares those raw probabilities for 193 holdout patients. Of the 131 with known outcomes, 21% died.

| Model | Mean | Median | 25–75% | Min–max | Rank agreement with Muse (Spearman) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Muse | 0.34 | 0.21 | 0.09–0.57 | 0.01–0.99 | — |
| clinical | 0.15 | 0.12 | 0.09–0.19 | 0.03–0.58 | 0.45 |
| labs | 0.25 | 0.15 | 0.08–0.36 | 0.01–0.91 | 0.47 |
| agglomerate | 0.25 | 0.16 | 0.09–0.33 | 0.02–0.90 | 0.39 |
| xgboost | 0.17 | 0.14 | 0.08–0.21 | 0.03–0.65 | 0.65 |
| transformer-baseline | 0.15 | 0.10 | 0.05–0.20 | 0.02–0.59 | 0.79 |
| transformer | 0.17 | 0.12 | 0.07–0.24 | 0.03–0.53 | 0.82 |

## Muse risks

In summary, these compare Muse's risks with the observed death rate and the trained models.

- Muse's mean risk is 0.34, against an observed death rate of 21%.
- A quarter of patients got 0.57 or more. Of the 4 with known outcomes and a risk of 0.95 or more, 2 survived.
- Muse used 37 distinct values for 193 patients.
- Its rank agreement with the trained models ranged from 0.39 (agglomerate) to 0.82 (transformer).

## How each predicts risk

Briefly, the trained models learn their probabilities from outcomes, and Muse states them directly.

Each trained model is fitted on past patients to output the probability of death within 730 days after the landmark day. The fit minimises a weighted log loss, with weights for patients whose follow-up ended early, which pulls predictions toward the real death rate.

Muse never sees an outcome. It reads the raw tables and uses medical knowledge from pretraining to state a probability. Nothing ties that number to this group's death rate.

There is no model code for Muse. The prompt in `scripts/muse_holdout.py` asks for the risks, and the script reads each risk as Muse gave it.

```python
# prompt: "For each patient include a prediction row with its original row_id and a risk in [0, 1]."
if row.get("kind") == "prediction" and row.get("row_id") in keys \
        and isinstance(row.get("risk"), (int, float)):
    scores.setdefault(row["row_id"], row["risk"])
```
