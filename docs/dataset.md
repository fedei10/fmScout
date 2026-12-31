# Dataset and feature dictionary

The source is the user-supplied UTF-8 file `data/raw/scoutiq_players.csv`. Its SHA-256 is `6dc08b988c77f726c55c2cf984a401927072bbeb7a19f88cf40749d78279793e`. The repository supplies no provider URL, license, collection date, detailed event definitions or mid-season transfer policy. Verify those before public distribution. The raw file is ignored by Git. Review notebook outputs and player-level reports before publishing too.

## Coverage

One row represents one outfield player in a season. The two seasons cover 1,845 distinct IDs, 110 clubs and 106 nationality codes. There are 96 clubs per season. The data has no missing values, duplicate rows, duplicate player-season keys or invalid numeric domains under the implemented checks. The minimum exposures are 900 and 906 minutes respectively. We cannot infer the upstream selection procedure from that alone.

| League | 2024/25 | 2025/26 |
|---|---:|---:|
| Premier League | 280 | 292 |
| La Liga | 282 | 291 |
| Ligue 1 | 237 | 222 |
| Bundesliga | 240 | 246 |
| Serie A | 280 | 283 |
| Total | 1,319 | 1,334 |

There are 511 earlier-only and 526 later-only IDs. Among 808 returners, the recorded club changed for 152, league for 67 and primary role for 69. Names were stable and age advanced by one. An absent record need not mean departure from professional football. Join by ID, never club or name. A future file with duplicate keys is rejected for manual source review. If an authoritative season total exists, keep that alone. For verified non-overlapping stints sum exposure and events, then recompute rates. A passing percentage requires the correct denominator. Do not average percentages blindly.

## Identifiers and exposure

| Column | CSV inference | Use |
|---|---|---|
| player_id | int64 | Key for joins, splits and self-exclusion only |
| season | string | Defines chronology |
| player | string | Search and display |
| team | string | Recorded club, filter |
| league | string | Competition, filter |
| nation | string | Recorded nationality code, display |
| age | int64 | Age in years, filter and regression |
| positions | string | Ordered roles, hybrid-label error audit only |
| primary_position | string | First role, classification target, prior regression input and filter |
| minutes | int64 | Exposure, eligibility, filter and prior regression input |
| goals | int64 | Cumulative goals, derive scoring rate |
| assists | int64 | Cumulative assists, derive assisting rate |

DF means defender, MF midfielder and FW forward. There are no goalkeepers. Across the 1,319 earlier players, 358 have multiple listed roles. The target is always the first role.

## Performance inputs

These twelve float64 columns are shared by classification, advanced scouting and regression. The first three form the baseline shortlist.

| Column | Reason to include |
|---|---|
| shots_p90 | Shooting volume signals attacking involvement |
| passes_p90 | Passing volume distinguishes circulation roles |
| tackles_p90 | Defensive challenges help identify active defenders |
| pass_accuracy_pct | Completion efficiency complements pass volume, in 0–100 percent |
| key_passes_p90 | A proxy for chance creation |
| successful_dribbles_p90 | Ability to beat opponents on the ball |
| interceptions_p90 | Anticipation and disruption of opposition passes |
| aerials_won_p90 | Aerial involvement at both ends |
| ball_recoveries_p90 | Regaining possession |
| completed_crosses_p90 | Wide attacking supply |
| clearances_p90 | Defensive interventions near danger |
| completed_final_third_passes_p90 | Advanced passing involvement, an imperfect progression proxy |

There are no explicit progressive carries, progressive passes, touches, possession percentages, xG, xA, injury dates or match-level events. Dribbling, final-third passes, circulation and recoveries give only indirect evidence about progression and possession. Do not interpret activity rates as pure ability.

## Derived columns

- `goals_p90` and `assists_p90` equal the respective count multiplied by 90 and divided by minutes. These earlier rates enter regression.
- `ga_p90` is their sum and supplies the persistence benchmark. Avoid exact collinearity by omitting it from the learned regressors.
- `next_season_ga_per90` is the later sum of goals and assists multiplied by 90 and divided by later minutes. It is the response only.
- `split` assigns development or test by ID and never enters a model.

In 2024/25 the mean goal total was 3.02 versus a median of 2. The 1.5 IQR rule flags 74 goal totals. They remain in the data. Pass volume and accuracy correlated at 0.763 and key passes and completed crosses at 0.728. Correlation can reflect roles or team style. See the season-specific distribution and correlation CSVs under `reports/metrics`.
