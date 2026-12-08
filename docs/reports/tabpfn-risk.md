# TabPFN-4 predicted risk

Briefly, TabPFN-4 and the trained models each give a probability of death within 730 days after day 30. This compares those probabilities for 193 holdout patients. Of the 131 with known outcomes, 21% died.

| Model | Mean | Median | 25–75% | Min–max | Rank agreement with TabPFN-4 (Spearman) |
| --- | ---: | ---: | ---: | ---: | ---: |
| TabPFN-4 | 0.21 | 0.18 | 0.07–0.31 | 0.01–0.74 | — |
| clinical | 0.15 | 0.12 | 0.09–0.19 | 0.03–0.58 | 0.15 |
| labs | 0.25 | 0.15 | 0.08–0.36 | 0.01–0.91 | 0.84 |
| agglomerate | 0.25 | 0.16 | 0.09–0.33 | 0.02–0.90 | 0.78 |
| xgboost | 0.17 | 0.14 | 0.08–0.21 | 0.03–0.65 | 0.77 |
| transformer-baseline | 0.15 | 0.10 | 0.05–0.20 | 0.02–0.59 | 0.70 |
| transformer | 0.17 | 0.12 | 0.07–0.24 | 0.03–0.53 | 0.77 |

- TabPFN-4's mean risk is 0.21, against an observed death rate of 21%.
- Its rank agreement with the trained models ranged from 0.15 (clinical) to 0.84 (labs).

Like the trained models, TabPFN-4 learns from the train patients' outcomes and censoring weights. Unlike them, it is not fitted by gradient descent: a model pretrained on synthetic tables reads the train rows as context and predicts each holdout row in one pass.
