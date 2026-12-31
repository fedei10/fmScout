# Position classification

**Intended use.** Infer the listed primary outfield role from twelve performance indicators. A hybrid label is reduced to the first role. Never use this result alone to assign a tactical role.

**Protocol.** Of 1,319 earlier players, 644 were midfielders, 490 defenders and 185 forwards. Stratified splitting reserved 264 players. A majority dummy, standardized multinomial logistic regression and a random forest used identical five-fold development partitions. Select the highest mean macro F1. Scaling and class weighting were evaluated inside the development process. The chosen logistic model used regularization strength alpha 10 and no class weighting.

| Candidate | CV macro F1 ± SD | Test macro F1 | Accuracy | Balanced accuracy | Macro precision | Macro recall | Weighted F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Majority | .2187 ± .0000 | .2188 | .4886 | .3333 | .1629 | .3333 | .3208 |
| Logistic | .8437 ± .0216 | .8611 | .8826 | .8475 | .8783 | .8475 | .8819 |
| Forest | .8361 ± .0235 | .8626 | .8864 | .8380 | .9014 | .8380 | .8844 |

**Decision.** The forest led by 0.0015 on test macro F1. Logistic regression won validation, has interpretable coefficients and identified 27 of 37 forwards versus 25 for the forest. The small test difference provides little reason to accept extra complexity. There is no claim of statistical superiority.

| Recorded / predicted | DF | MF | FW |
|---|---:|---:|---:|
| DF | 88 | 10 | 0 |
| MF | 6 | 118 | 5 |
| FW | 0 | 10 | 27 |

Every logistic error involved midfield. Hybrid players accounted for 20 errors in 79 cases versus 11 in 185 single-role cases. A midfielder can create and finish chances or recover and clear the ball, so the label may compress overlapping roles. Clearances, shots and recoveries had the largest permutation effects. A correlated alternative can mask importance. The probabilities are model scores without a separate calibration study.

[Confusion matrices](../figures/classification/logistic/diagnostics.png) · [Logistic coefficients](../metrics/classification/logistic/coefficients.csv) · [Forest importance](../figures/classification/forest_classifier/importance.png)
