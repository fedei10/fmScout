# Style retrieval

**Use.** Suggest candidates for further scouting. The baseline uses shooting, passing and tackling rates. The advanced profile adds passing efficiency, creation, dribbling, ball recovery, interceptions, aerials, crossing, clearances and advanced passing. See the [feature rationale](../../docs/dataset.md).

**Protocol.** Split 808 returning IDs into 646 development and 162 test IDs. Each development fold fits a scaler on earlier training records and searches only the validation IDs in the later gallery. Choose scaler and preset by mean reciprocal rank. On the final evaluation each earlier query searches all 162 later held-out records, including itself. Rank one scores 1, rank two scores 0.5. Gallery sizes affect difficulty. Use within-cohort comparisons.

| Features | CV MRR ± SD | Test MRR | Hit@1 | Hit@5 | Hit@10 |
|---|---:|---:|---:|---:|---:|
| 3 | .2322 ± .0126 | .2017 | .0864 | .2840 | .4568 |
| 12 | .6102 ± .0298 | .5858 | .4506 | .7346 | .8272 |

**Selection and sensitivity.** Standard scaling and equal weights won the advanced comparison. On development folds, doubling the configured attacking dimensions moved MRR from .6102 to .5965. Doubling the defensive group gave .5877. Robust scaling with equal weights yielded .6082. These presets sample only a few plausible preferences. Interactive Euclidean distances and custom weights are exploratory.

**Shortlists.** Remove the query identity before comparing top-ten alternatives. On average 3.25 players were shared, or 32.5%. Mean per-query Jaccard was .2103. Jaccard divides shared count by union size. In the held-out Mikel Merino example, Lucas Paquetá rose from ninth to third, Giuliano Simeone dropped out and Cesare Casadei entered first. Positive changes indicate an improved rank among shared entries. A blank rank means outside the top ten.

**Limitations.** Advanced Hit@10 was 82.3% for defenders (62), 79.7% for midfielders (79) and 95.2% for forwards (21). Responsibilities can change between seasons. Identity stability does not measure future success after a transfer. The dashboard searches a broader same-season pool and excludes the reference ID, so these retrieval scores cannot be assigned to its recommendations.

[Weight grid](../metrics/scouting/advanced/search.csv) · [Rank changes](../metrics/scouting/rank_changes.csv) · [Overlap](../metrics/scouting/overlap.csv)
