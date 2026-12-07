# Expanded-event results: Florence road-inundation exposure

**Label standard:** reviewed extent-derived road exposure. This is not direct human road-flood ground truth or vehicle passability.

**Interpretation:** this test contains 65 positive roads and only one negative (98.5% positive). A random 20-road shortlist already finds 19.70 positives on average and has a 69.7% chance of finding 20/20. Every tested model achieved 20/20, so this result does not establish a best architecture or demonstrate broadly reliable 100% precision. Keep the result as a frozen, highly flood-enriched exposure test.

Rutgers job 1358082 completed six matched runs. The new held-out event is Hurricane Florence 2018, all three Inundation2Depth sites.
All 66 candidate roads, including 65 flooded roads, were scored without test fitting or checkpoint selection.

Road-focused mean precision at 20: **100.0%**. Matched multi-event whole-crop control: **100.0%**.
The observed road-focus difference was 0.0 percentage points.
Individual seed counts were [20, 20, 20] versus [20, 20, 20].

| Model | Flooded found / 20 | Precision at 20 | AP |
| --- | ---: | ---: | ---: |
| road_2026 | 20 | 100.0% | 1.000 |
| road_2027 | 20 | 100.0% | 1.000 |
| road_2028 | 20 | 100.0% | 1.000 |
| global_2026 | 20 | 100.0% | 1.000 |
| global_2027 | 20 | 100.0% | 1.000 |
| global_2028 | 20 | 100.0% | 1.000 |
| original_post_logistic | 20 | 100.0% | 1.000 |
| Germany_only_2026 | 20 | 100.0% | 0.997 |
| frozen_head_2026 | 20 | 100.0% | 0.997 |
| FloodNet_2026 | 20 | 100.0% | 1.000 |
| Germany_only_2027 | 20 | 100.0% | 0.996 |
| frozen_head_2027 | 20 | 100.0% | 0.999 |
| FloodNet_2027 | 20 | 100.0% | 1.000 |
| Germany_only_2028 | 20 | 100.0% | 0.993 |
| frozen_head_2028 | 20 | 100.0% | 0.996 |
| FloodNet_2028 | 20 | 100.0% | 1.000 |
| multievent_road_2026 | 20 | 100.0% | 1.000 |
| multievent_road_2027 | 20 | 100.0% | 1.000 |
| multievent_road_2028 | 20 | 100.0% | 1.000 |
| multievent_global_2026 | 20 | 100.0% | 1.000 |
| multievent_global_2027 | 20 | 100.0% | 1.000 |
| multievent_global_2028 | 20 | 100.0% | 1.000 |

The maximum possible precision at 20 on this candidate set is **100.0%** because of the number of flooded roads available.
A random shortlist would find 19.70 flooded roads on average.
Recall at 20 is 30.8%: 20 of the 65 positive roads are inspected, leaving 45 outside the budget. Near-perfect AP is also weak evidence for broad discrimination when the test has only one negative.
The three seeds reuse the same test event and are not independent geographic replications. No winner should be chosen using these test scores.

Training events: Germany flood 2021, Hurricane Harvey 2017, Hurricane Matthew 2016. Validation events: Hurricane Ian 2022, Hurricane Laura 2020.
The road-focused model pools features using known road geometry; its input masks contain no flooding labels. The global control shares the architecture and training data but uses all-ones masks.
CRASAR training crops use localized polygon/road-overlap targets; Germany retains its source-road labels. Florence targets use the preregistered conservative extent-overlap rule (at least five meters and ten percent of the clipped line; zero overlap for negatives; ambiguous cases excluded), with fixed mean-logit aggregation.
The dataset is aerial imagery with annotation rules and road units different from SpaceNet. This is one event and does not establish broad reliability or satellite deployment performance.

All 3,948 earlier result-file hashes and every prior checkpoint matched their frozen reference. Full rankings and top-20 exports passed independent count, ID, label, sort, and AP audits.
The Hurricane Florence 2018 evaluation is now frozen; preserve it outside future fitting and model selection.

Read [EVENT_EXPANSION_PLAN.md](../protocols/EVENT_EXPANSION_PLAN.md), [metrics](../../results/event_expansion/heldout/metrics.json), [input QA](../../results/event_expansion/heldout/test_input_qa.jpg), and [verification](../../results/event_expansion/heldout/verification.json).

The new test labels measure reviewed extent-derived road inundation exposure, not direct human road labels or vehicle passability. Extent mapping used model assistance plus visual review; positional errors, bridges and image timing can affect these labels. Do not compare this score as if it had the same label standard as the older road-annotation tests.

## Data and conclusions

The completed development dataset contains 2,037 training road segments (1,037 positive labels; 26,610 crops) and 17,364 validation segments (255 positive labels; 25,003 crops). Validation includes 227 Ian positives and 28 Laura positives after coverage/deduplication checks; 491 spatial groups were collapsed or excluded. This is a substantial improvement over the earlier five-positive validation set. Training is Germany, Harvey, and Matthew; validation is Ian and Laura; Florence was evaluated only after all six chosen checkpoints were fixed.

At the selected checkpoints, development performance was:

| Seed | Focused validation hits / 20 | Global validation hits / 20 | Focused mean event AP | Global mean event AP |
| --- | ---: | ---: | ---: | ---: |
| 2026 | 17 | 11 | 0.620 | 0.514 |
| 2027 | 18 | 15 | 0.623 | 0.553 |
| 2028 | 17 | 17 | 0.604 | 0.599 |

Hits use one top-20 list across the full validation candidates; AP is averaged equally across the two validation events. These are checkpoint-selection results, with optimistic selection bias. They support keeping road focus as a development candidate but do not replace independent testing or isolate the effect of adding Matthew data. The changed validation population also prevents a direct score-for-score comparison with the previous five-positive validation experiment.

The 66 test candidates comprise 40/40 positives in Hancheys Store, 19/20 in Chinquapin, and 6/6 in Wallace. Source provenance records ten additional short, ambiguous, or unobserved fragments excluded by the frozen rules. These are small flood-selected footprints. The single clear candidate is insufficient to estimate performance across the variety of dry-road false alarms seen in earlier tests.

All 22 models found 20/20 here. This supports no claim that the new training or road focus caused an improvement over the old models on Florence. It also provides no ResNet/EfficientNet comparison; all fitted models use MobileNet-based encoders. The earlier Michael matched-control result remains a separate reference and was not overwritten or rescored.

Training and evaluation are finished, all downloads are complete, and the audit passed: 3,948 pre-existing result-file hashes, all 22 rankings/AP/top-20 exports, six selected checkpoint epochs/hashes, 16 prior checkpoints, source manifest hashes, and event/ID separation. The source-image footprint audit confirms Matthew and Florence sites are disjoint. Prediction files and their original freeze hashes are unchanged.

The next study needs a preregistered event/area containing a meaningful mixture of flooded and clear roads, with enough independent examples of both and preferably road-specific reviewed labels. Preserve this Florence benchmark as recorded; do not add negatives or change thresholds after seeing these scores. Expand a separate development benchmark before using it to compare additional backbones.
