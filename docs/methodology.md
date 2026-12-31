## How ScoutIQ works

The CRISP-DM lifecycle connects a football question to an evaluation that a scout can interpret. These results refer to the supplied two-season snapshot.

### 1. Business understanding

We study three decisions for outfield players. Infer a primary role from a statistical profile, shortlist similar players and estimate next-season goals plus assists per 90. Each has its own benchmark and failure mode. A similar player can still be a poor tactical fit.

### 2. Data understanding

The local CSV contains 2,653 player-seasons in five leagues. Its 1,319 earlier records and 1,334 later records share 808 player IDs. The primary label agrees with the first listed role throughout. Keep hybrid players because they represent real ambiguity. The original EDA explored all earlier labels before the split, so the holdout is independent of fitting and tuning but was not completely unseen during exploration.

### 3. Data preparation

Validate schema, positive exposure, count domains, percentages and unique player-season keys. Never add club rows to a season total. Reject ambiguous duplicates for source review. With one row per player per season, joining by ID retains players who move clubs.

Convert cumulative goals and assists using 90 × events / minutes. For instance, 31 goals in 2,915 minutes gives 0.957 goals per 90. Preserve the eleven supplied event rates and passing accuracy. Invalid exposures give undefined rates in the helper and fail raw validation. Review extreme values instead of erasing exceptional performances.

Use a reproducible 80/20 player split stratified on the earlier primary role. The earlier classification population gives 1,055 development and 264 test players. Scouting and regression share 646 development and 162 test returners. Separate tasks have separate models. No predictions from one task are features of another.

### 4. Modeling

**Position.** Fit logistic regression with standardized statistics and a random forest on the same twelve performance inputs. A majority dummy measures what class frequency alone can achieve. IDs, club, league, age, playing time and both position fields are excluded. A logistic class score is a weighted sum plus intercept. The forest combines trees that can learn interactions.

**Scouting.** Compare shots, passes and tackles with a twelve-feature profile. Standard or robust scaling is fitted on earlier training players. Multiply each scaled coordinate by the square root of its weight. Cosine compares directions relative to the fitted center. Euclidean distance also responds to magnitude. Nearest-neighbor identity retrieval retains the matching next-season ID. Interactive lists remove it and apply filters before ranking.

**Prediction.** Join by ID and require at least 900 minutes twice. The target is 90 × (later goals + later assists) / later minutes. Use earlier performance, age, minutes, primary role and separate scoring and assisting rates. Compare repeating the previous G+A rate with linear regression, Ridge, a forest and gradient boosting. Ridge shrinks coefficients, while boosting fits successive corrections. Keep the combined rate out of the linear inputs because it is the sum of two existing features.

### 5. Evaluation

Use five development folds, stratified for position and scouting. Fit preprocessing inside folds. Choose by mean macro F1, mean reciprocal rank or minimum MAE. Report standard deviation across folds. Lock the choices before scoring the prespecified comparisons on the holdout. The winning CV score is a tuning estimate. The holdout supplies the independent performance estimate for that configuration.

- Logistic regression achieved 0.861 macro F1. Ten forwards and ten defenders were classified as midfielders.
- The twelve-feature search retrieved the same player within ten ranks for 82.7% of queries against 45.7% for three features. The candidate gallery contains 162 held-out identities. The average Jaccard overlap between alternative shortlists was 0.210.
- Random forest regression achieved 0.0945 MAE versus 0.1184 for persistence in this transition. Group errors vary with role and exposure.

Permutation importance measures holdout deterioration after shuffling a feature. Correlated features can substitute for each other. Player explanations replace one input at a time with its development median or modal role. Neither technique establishes causation.

### 6. Deployment

Local scripts save Joblib pipelines and reports. MLflow stores parameters, metrics, split IDs, the data fingerprint and artifacts in three experiments with a SQLite backend. Selected supervised models receive registry versions. Streamlit caches files by modification time and performs inference without model fitting. A new dataset requires revalidation and a fresh run.

### Limits and next steps

The sample excludes goalkeepers and low-minute players. Returners played a median 2,119 earlier minutes compared with 1,633 for others. Requiring future participation creates selection and survivorship bias. Injuries, transfers, minutes, changes of role and tactics can change performance. Extreme scoring may regress toward the mean. One transition cannot validate another season. Collect a third season for a true temporal test, confirm upstream transfer rules and seek expert judgments for shortlist quality.
