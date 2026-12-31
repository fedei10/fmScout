# TEK-UP oral defense

## Eight-minute presentation plan

| Time | Show | Explain |
|---|---|---|
| 0–1 min | Overview pitch | Define primary role, analogous style and G+A rate. Each needs a different benchmark. |
| 1–2 min | Data and preprocessing diagram | One row per player-season. Match 808 returners and show why only earlier features enter forecasting. |
| 2–3 min | Explorer | Use Mbappé's 31 goals in 2,915 minutes to derive 0.957 goals per 90. Explain what the reference group means on a radar. |
| 3–4 min | Position Classification | Read the forward row aloud. Of 37 forwards, 27 were correctly classified and ten were labeled midfielders. |
| 4–5 min | Scouting Engine | Compare 3 and 12 features with the same reference player. Change one filter. Explain why identity is excluded here and included in retrieval evaluation. |
| 5–6 min | Performance Prediction | Show one held-out case with its observed rate and persistence. Explain positive and negative residuals. |
| 6–7 min | Model Evaluation and MLflow | Compare validation and holdout scores. Show the split file, a confusion matrix and the registered model. |
| 7–8 min | Limits | Explain why an unseen player is different from an unseen season. Request a third season and expert shortlist judgments. |

## Questions a professor may ask

**Why is the observation unit important?** Two teams for one player could lead to two rows and leakage across a split. The current key is unique. The validator stops on future duplicates until the aggregation rule is known.

**Why do you retain outliers?** An exceptional striker can be valid. The IQR screen identifies candidates for review. Automatic deletion would bias the population.

**Why divide by minutes?** Counts depend on opportunities. Two goals in 180 minutes is one per 90. Small exposures make rates noisy. Per-90 adjustment does not remove tactical or team effects.

**Is using primary position in regression leakage?** The earlier role is known when forecasting. It is excluded when position itself is the classification target. The later role is excluded from regression.

**Why macro F1?** Per-role F1 is the harmonic mean of precision and recall. An unweighted average gives the 185 forwards equal influence with the 644 midfielders. Balanced accuracy averages class recalls.

**Why does a dummy get almost 49% accuracy?** The most common test role accounts for 129 of 264 players. The dummy never retrieves a forward or defender, which macro F1 exposes.

**Why keep logistic regression when forest test F1 is higher?** The validation rule was fixed before test scoring. Switching on the basis of test results would turn the holdout into another tuning set.

**What is the role of regularization?** It penalizes large coefficients and can improve stability when predictors overlap. Ridge is especially relevant because football activity measures are correlated.

**Why standardize before cosine?** Cosine removes vector length, but changing the units of a single feature still changes direction. Centering also makes similarity reflect deviations from typical activity. Opposing profiles can have negative cosine similarity.

**Does retrieval prove two players are interchangeable?** No. The identity task measures whether a player remains recognizable. A club needs human evaluation of suitability, league context and role. A stable player may still be a poor replacement.

**What is the difference between MRR and Hit@10?** A correct rank of ten receives a hit and contributes 0.1 to MRR. Rank one contributes 1 to both. A missed top ten still contributes the reciprocal of its full rank.

**Why prefer MAE?** It measures average absolute error in G+A per 90, directly interpretable to scouts. RMSE penalizes large misses more. Ridge led on several secondary metrics, which is useful context.

**What is survivorship bias here?** The model sees returners with enough future minutes. Returners already played more in the earlier season. A player absent through injury or a move outside these leagues may be missing entirely.

**Can you forecast 2026/27 reliably?** This experiment cannot answer that. Freeze the current pipeline and score a later transition without tuning on it. A third season would allow a first external time check.

**What can MLflow reproduce?** The recorded snapshot fingerprint, split IDs, features, settings, searches, metrics and pipelines support inspection. Reproducing the raw observations still requires the original CSV.

## Closing statement

Performance profiles strongly distinguish broad roles. Twelve features improved identity retrieval on the restricted gallery. The selected regression model reduced holdout MAE relative to repeating the previous rate. These are conditional results from one historical transition. For an operational trial, obtain time-separated validation and independent scouting judgments.
