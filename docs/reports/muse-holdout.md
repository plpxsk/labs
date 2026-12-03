# Muse day-30 holdout

Muse run `a4def3` compared with model run `cb1dedb934844207b2ac35c7d38b189a` on the 193 of 193 patients Muse scored. Weighted AUC used the 131 with known outcomes.

![Weighted AUC by model](muse-holdout-auc.png)

| Model | Weighted AUC | 95% interval |
| --- | ---: | ---: |
| Muse | 0.704 | 0.593–0.813 |
| clinical | 0.592 | 0.469–0.716 |
| labs | 0.686 | 0.569–0.794 |
| agglomerate | 0.662 | 0.549–0.776 |
| xgboost | 0.700 | 0.581–0.812 |
| transformer-baseline | 0.687 | 0.581–0.801 |
| transformer | 0.691 | 0.588–0.804 |

## Muse feature importance

Muse was asked to split 100 points across the input columns. Its rows are shown as given.

| Feature | Points | Direction | Comparison |
| --- | ---: | --- | --- |
| labs.value | 30 | mixed | higher b2m/creatinine/calcium/LDH vs lower albumin/hemoglobin/platelets |
| visits.ecog | 28 | higher_risk | higher ECOG (worse performance status, 3 vs 0) |
| patients.age | 22 | higher_risk | higher age (older vs younger) |
| labs.lab | 7 | mixed | depends on lab type |
| labs.day | 4 | unclear |  |
| visits.day | 4 | unclear |  |
| patients.sex | 3 | higher_risk | male vs female |
| labs.units | 2 | unclear |  |
