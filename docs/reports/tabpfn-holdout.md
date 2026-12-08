# TabPFN-4 day-30 holdout

Briefly, TabPFN-4 (`v4_default`, tabpfn-client 0.11.4) was fitted on the 517 day-30 train patients with known outcomes, using the trained models' censoring weights. TabPFN-4 run `9dd98d` is compared with model run `cb1dedb934844207b2ac35c7d38b189a`.

All 193 holdout patients were scored. Weighted AUC used the 131 with known outcomes. Muse is from Muse run `a4def3`.

![Weighted AUC by model](tabpfn-holdout-auc.png)

| Model | Weighted AUC | 95% interval |
| --- | ---: | ---: |
| TabPFN-4 | 0.721 | 0.612–0.830 |
| Muse | 0.704 | 0.593–0.813 |
| clinical | 0.592 | 0.469–0.716 |
| labs | 0.686 | 0.569–0.794 |
| agglomerate | 0.662 | 0.549–0.776 |
| xgboost | 0.700 | 0.581–0.812 |
| transformer-baseline | 0.687 | 0.581–0.801 |
| transformer | 0.691 | 0.588–0.804 |

## TabPFN-4 interpretation

In summary, two methods show which inputs TabPFN-4 relies on. Lab masking measures the effect on accuracy. SHAP measures the effect on each predicted risk.

### Lab masking

Each lab was hidden in turn for every holdout patient, and TabPFN-4 predicted again from the same fit. Positive means the lab helped. Correlated labs can stand in for each other.

![AUC lost by masking each lab](tabpfn-holdout-masking.png)

| Lab | Full minus masked AUC | 95% interval |
| --- | ---: | ---: |
| Albumin | 0.022 | -0.001–0.046 |
| Calcium | 0.010 | -0.007–0.028 |
| B2M | 0.010 | -0.026–0.051 |
| Neutrophils | 0.009 | 0.000–0.020 |
| Lambda FLC | 0.009 | -0.005–0.025 |
| CRP | 0.006 | -0.009–0.021 |
| Platelets | 0.005 | -0.031–0.041 |
| LDH | 0.005 | -0.028–0.034 |
| Leukocytes | 0.005 | -0.008–0.018 |
| IgM | 0.003 | -0.003–0.012 |
| M protein | 0.001 | -0.007–0.010 |
| Kappa FLC | 0.001 | -0.005–0.007 |
| Creatinine | -0.002 | -0.018–0.014 |
| IgA | -0.002 | -0.010–0.006 |
| IgG | -0.002 | -0.009–0.004 |
| Glucose | -0.002 | -0.017–0.013 |
| BUN | -0.003 | -0.017–0.012 |
| Hemoglobin | -0.004 | -0.018–0.009 |
| Total protein | -0.008 | -0.029–0.010 |

### SHAP feature importance

Permutation SHAP splits each predicted risk into one part per input. Points are the mean absolute part, scaled to sum to 100 like Muse's points. Direction compares the mean part in the highest and lowest observed quartiles, or the two levels of a binary input. A missing lab is its own value, so it can carry risk too.

![SHAP feature importance](tabpfn-holdout-shap.png)

| Group | Points |
| --- | ---: |
| Labs | 82 |
| ECOG | 8 |
| Age | 7 |
| Sex | 2 |

| Feature | Points | Direction | Comparison |
| --- | ---: | --- | --- |
| B2M | 13.2 | higher_risk | top vs bottom quartile (≥ 6.2 vs ≤ 2.6 mcg/mL) |
| LDH | 8.8 | higher_risk | top vs bottom quartile (≥ 3.55 vs ≤ 2.28 ukat/L) |
| Platelets | 8.6 | lower_risk | top vs bottom quartile (≥ 260 vs ≤ 161 x10^9 cells/L) |
| Age | 7.2 | higher_risk | top vs bottom quartile (≥ 68 vs ≤ 57) |
| Albumin | 6.6 | lower_risk | top vs bottom quartile (≥ 41 vs ≤ 32 g/L) |
| Hemoglobin | 4.5 | lower_risk | top vs bottom quartile (≥ 7.63 vs ≤ 5.89 mmol/L) |
| Neutrophils | 4.5 | higher_risk | top vs bottom quartile (≥ 4.66 vs ≤ 2.36 x10^9 cells/L) |
| Lambda FLC | 4.3 | higher_risk | top vs bottom quartile (≥ 13.1 vs ≤ 0.5 mg/dL) |
| Total protein | 3.9 | lower_risk | top vs bottom quartile (≥ 10.7 vs ≤ 7.9 g/dL) |
| Leukocytes | 3.6 | higher_risk | top vs bottom quartile (≥ 7.9 vs ≤ 4.6 x10^9 cells/L) |
| Creatinine | 3.6 | lower_risk | top vs bottom quartile (≥ 115 vs ≤ 71.6 umol/L) |
| Glucose | 3.5 | higher_risk | top vs bottom quartile (≥ 6.6 vs ≤ 5.06 mmol/L) |
| BUN | 3.4 | higher_risk | top vs bottom quartile (≥ 8.57 vs ≤ 5 mmol/L) |
| Calcium | 3.1 | higher_risk | top vs bottom quartile (≥ 2.52 vs ≤ 2.25 mmol/L) |
| CRP | 3.1 | higher_risk | top vs bottom quartile (≥ 0.89 vs ≤ 0.18 mg/dL) |
| ECOG 1 | 2.8 | higher_risk | ECOG 1 = 1 vs 0 |
| ECOG missing | 2.8 | higher_risk | ECOG missing = 1 vs 0 |
| Male | 2.5 | higher_risk | Male = 1 vs 0 |
| IgG | 2.0 | higher_risk | top vs bottom quartile (≥ 53.7 vs ≤ 4.92 g/L) |
| M protein | 1.9 | higher_risk | top vs bottom quartile (≥ 4.5 vs ≤ 1.5 g/dL) |
| IgA | 1.7 | lower_risk | top vs bottom quartile (≥ 2.12 vs ≤ 0.22 g/L) |
| ECOG 2 | 1.6 | higher_risk | ECOG 2 = 1 vs 0 |
| IgM | 1.4 | lower_risk | top vs bottom quartile (≥ 0.27 vs ≤ 0.1 g/L) |
| ECOG 3 | 0.8 | higher_risk | ECOG 3 = 1 vs 0 |
| Kappa FLC | 0.6 | higher_risk | top vs bottom quartile (≥ 66.8 vs ≤ 1.39 mg/dL) |
| Sex missing | 0.0 | unclear |  |
