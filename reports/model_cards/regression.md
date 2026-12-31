# Next-season G+A per 90

**Use.** Estimate a rate conditional on at least 900 minutes in both seasons. The 646 development players and 162 holdout players are disjoint. The earlier position stratifies the holdout. Five shuffled development folds select the lowest mean absolute error. All input fields precede the target season.

| Model | CV MAE ± SD | MAE | RMSE | R² | Median absolute error |
|---|---:|---:|---:|---:|---:|
| Persistence | .1200 ± .0044 | .1184 | .1681 | .4086 | .0818 |
| Linear | .1011 ± .0051 | .0961 | .1294 | .6499 | .0717 |
| Ridge | .1005 ± .0049 | .0954 | .1278 | .6581 | .0658 |
| Forest | .0997 ± .0054 | .0945 | .1285 | .6547 | .0694 |
| Gradient boosting | .1011 ± .0045 | .1006 | .1372 | .6063 | .0736 |

**Decision.** The selected 150-tree forest used all features per split and a minimum of ten samples per leaf. Its MAE was about 20.2% lower than persistence in this holdout. Ridge led on RMSE, R² and median error. The very small MAE difference between Ridge and the forest warrants caution.

**Diagnostics.** Residual means actual minus prediction. Shots and key passes were the leading permutation features. Chances can carry signal when realized scoring is noisy. Regression to the mean can pull exceptionally high or low rates toward typical values. These mechanisms are plausible explanations, not causal estimates.

| Earlier group | Players | MAE |
|---|---:|---:|
| DF | 62 | .0588 |
| MF | 79 | .1191 |
| FW | 21 | .1074 |
| 900–1,499 minutes | 33 | .1022 |
| 1,500–2,399 | 68 | .1048 |
| 2,400 or more | 61 | .0789 |

Lower absolute error for defenders may reflect their narrower scoring range. The sample excludes players who failed to return or play enough minutes. Injuries, changing minutes, transfers and tactics are not modeled as known future inputs. Future eligibility cannot be known at prediction time. Only 2024/25 to 2025/26 was evaluated. Obtain another season before claiming temporal generalization.

[Diagnostics](../figures/regression/forest_regressor/diagnostics.png) · [Permutation importance](../figures/regression/forest_regressor/importance.png) · [Residuals](../metrics/regression/forest_regressor/predictions.csv)
