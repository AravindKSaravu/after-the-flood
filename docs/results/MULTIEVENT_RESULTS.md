# Multi-event road-focused results

Rutgers job 1357150 completed six matched runs. The new held-out event is Hurricane Michael 2018, Mexico Beach, earliest dated road scene only.
All 282 candidate roads, including 6 flooded roads, were scored without test fitting or checkpoint selection.

Road-focused mean precision at 20: **13.3%**. Matched multi-event whole-crop control: **3.3%**.
The observed road-focus difference was 10.0 percentage points.
Individual seed counts were [3, 3, 2] versus [1, 0, 1].

| Model | Flooded found / 20 | Precision at 20 | AP |
| --- | ---: | ---: | ---: |
| road_2026 | 3 | 15.0% | 0.085 |
| road_2027 | 3 | 15.0% | 0.303 |
| road_2028 | 2 | 10.0% | 0.088 |
| global_2026 | 1 | 5.0% | 0.054 |
| global_2027 | 0 | 0.0% | 0.049 |
| global_2028 | 1 | 5.0% | 0.059 |
| original_post_logistic | 1 | 5.0% | 0.045 |
| Germany_only_2026 | 1 | 5.0% | 0.192 |
| frozen_head_2026 | 1 | 5.0% | 0.045 |
| FloodNet_2026 | 0 | 0.0% | 0.020 |
| Germany_only_2027 | 0 | 0.0% | 0.026 |
| frozen_head_2027 | 1 | 5.0% | 0.032 |
| FloodNet_2027 | 0 | 0.0% | 0.027 |
| Germany_only_2028 | 1 | 5.0% | 0.052 |
| frozen_head_2028 | 1 | 5.0% | 0.043 |
| FloodNet_2028 | 0 | 0.0% | 0.025 |

The maximum possible precision at 20 on this candidate set is **30.0%** because of the number of flooded roads available.
A random shortlist would find 0.43 flooded roads on average.
Report recall at 20 and AP alongside precision; an 80–85% precision-at-20 target is mathematically impossible on this candidate set.
The three seeds reuse the same test event and are not independent geographic replications. No winner should be chosen using these test scores.

Training used the original Germany training roads plus CRASAR Hurricane Harvey and Laura scenes. Hurricane Ian alone selected checkpoints.
The road-focused model pools features using known road geometry; its input masks contain no flooding labels. The global control shares the architecture and training data but uses all-ones masks.
CRASAR training crops use localized polygon/road-overlap targets; Germany retains its source-road labels. Test labels describe any flooding along the full source road, with fixed mean-logit aggregation.
The dataset is aerial imagery with annotation rules and road units different from SpaceNet. This is one event and does not establish broad reliability or satellite deployment performance.

All 3,894 earlier result-file hashes and every prior checkpoint matched their frozen reference. Full rankings and top-20 exports passed independent count, ID, label, sort, and AP audits.
The Michael evaluation is now frozen; preserve it outside future fitting and model selection.

Read [MULTIEVENT_PLAN.md](../protocols/MULTIEVENT_PLAN.md), [metrics](../../results/multievent/heldout/metrics.json), [input QA](../../results/multievent/heldout/test_input_qa.jpg), and [verification](../../results/multievent/heldout/verification.json).

## What improved and what remains weak

Road focus added 2, 3, and 1 flooded roads relative to the matched control for seeds 2026, 2027, and 2028. Mean recall at 20 increased from 11.1% to 44.4%, and mean AP increased from 0.054 to 0.159. Every focused seed outperformed its matched control on both top-20 hits and AP. Since the control used the same data and architecture with all-ones masks, the result supports a benefit from supplying road geometry in this experiment.

The whole-crop multi-event control averaged fewer hits than the original model (0.67 versus 1). These results do not demonstrate that adding events alone improved the shortlist. The new road-focused approach improved over all previous models on top-20 hits, but individual AP comparisons vary. For example, the Germany-only seed 2026 had AP 0.192, above focused seeds 2026 and 2028. Focused seed 2027 had AP 0.303; the other two focused seeds had AP near 0.086. Preserve all seeds rather than selecting a winner from Michael.

A 13.3% precision result means roughly 17–18 of the first 20 inspections were false alarms under these flooding annotations. Finding two to three of six flooded roads is useful progress, but leaves half or more of the flooded roads outside the shortlist. The 30% precision ceiling explains why 80–85% is impossible on this scene; it does not explain away the remaining misses or establish high operational accuracy.

## Which flooded roads changed rank

The table includes every positive source road, without selecting favorable examples. IDs are shortened to eight characters; full IDs and annotation classes are in the frozen test manifest. A rank of 20 or less is caught by the inspection budget.

| Road ID prefix | Focused 2026 | Focused 2027 | Focused 2028 | Global 2026 / 2027 / 2028 | Original model |
| --- | ---: | ---: | ---: | --- | ---: |
| `237d9045` | 17 | 3 | 14 | 29 / 21 / 28 | 260 |
| `53f91e1e` | 176 | 227 | 239 | 260 / 260 / 265 | 227 |
| `57f903e4` | 15 | 2 | 6 | 20 / 26 / 12 | 160 |
| `5a7286ec` | 108 | 45 | 105 | 166 / 140 / 140 | 157 |
| `5fa89c38` | 12 | 7 | 25 | 25 / 45 / 34 | 163 |
| `6797da18` | 111 | 47 | 140 | 104 / 92 / 80 | 6 |

Road `237d9045` is a consistent new catch: all focused seeds put it in the first 20, while every global control and the original model miss it. It is the positive example in the saved [input QA](../../results/multievent/heldout/test_input_qa.jpg). The cyan review overlay shows the geometry mask, which combines the known road line and a four-meter buffer without exposing flooding labels.

Road `6797da18` shows a remaining failure: the original model caught it at rank 6, while every focused seed missed it. Its annotations include total flooding, destruction, and obstruction. Those labels establish the error; the saved two-example QA does not provide enough imagery to assign a visual cause to this particular miss. The six positive roads are spatially correlated: two share an endpoint and another is only about 12 meters away. They must not be treated as six independent disaster observations.

## Training scale and next step

The job trained on 1,541 road segments containing 379 positive source-road labels and 4,602 correlated crops:

| Training event | Segments | Positive segments |
| --- | ---: | ---: |
| Germany 2021, original train only | 385 | 95 |
| Hurricane Harvey 2017 | 526 | 256 |
| Hurricane Laura 2020 | 630 | 28 |

Ian validation contained 1,541 roads but only five positive roads, all in one of its two scenes. This is a fragile basis for selecting checkpoints. The next priority is broader development validation with more independent flooded roads and events, followed by a new event with enough positives to estimate ranking performance. Keep Michael, Idalia, Louisiana East, and the original Germany holdout out of fitting and selection. Additional epochs or a larger GPU are not established solutions to this limitation.

Retain road focus as a candidate architecture. The next controlled study should test its unresolved failures and aggregation settings on development data, including roads with mixed flooding and other damage, before a fresh test. Known road geometry and the publisher's manual alignment corrections are input assumptions; performance with uncorrected operational map geometry remains unmeasured. This is promising research evidence on one event, with limited support for general deployment claims.

## Independent completion checks

After download, an additional read-only verification checked the six chosen checkpoint epochs against Ian-only histories, all checkpoint and candidate-manifest hashes, event and ID separation, every saved full ranking and top-20 export, and all frozen Michael output hashes. All 3,894 historical result files still matched. No original or Michael prediction was regenerated or overwritten.

```powershell
.\.venv\Scripts\python analyze_multievent.py --job 1357150 --verify-only
```
