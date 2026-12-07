# Distinct-road experiment: interpretation and next steps

The experiment completed successfully, but it did **not** establish useful precision on the new Brazil event. Validation selected top-two pooling before test preparation. It found 1, 1 and 2 mapped-positive locations in twenty distinct-road checks: **6.7% mean precision**, versus **5.0%** for the previous expanded road-focused checkpoints. The descriptive gain is only 1.7 percentage points, and the identical random-queue procedure averages **10.8%**. This is not evidence of reliable improvement across events.

| Matched training method | Mean validation distinct P20 | Brazil distinct hits across seeds | Mean Brazil distinct P20 |
| --- | ---: | --- | ---: |
| Mean pooling, bag BCE control | 54.2% | 1, 1, 1 | 5.0% |
| Top-two pooling, bag BCE; selected on validation | 62.5% | 1, 1, 2 | 6.7% |
| Top-two pooling plus ranking loss | 59.2% | 2, 1, 2 | 8.3% |
| Previous expanded road-focused checkpoints | Different earlier selection protocol | 1, 1, 1 | 5.0% |
| Original frozen post-event logistic model | Different earlier selection protocol | 1 | 5.0% |
| Random ordering with the identical parent cap | Not fitted | Mean 2.16 | 10.8% |

Top-two pooling improved the matched validation control by 8.3 percentage points. That is a development finding on Ian and Laura, where repeated checkpoint selection occurred. It did not transfer to Brazil. Do not replace the validation-selected method with the ranking variant because its test number is higher. All three seeds reuse the same event; they are not three independent geographic tests. The random queue's central 95% simulation range is 0–5 hits, not a confidence interval proving a model difference.

![Validation and test precision](../../results/distinct_roads/review/validation_test.png)

The test contains 2,747 locations, 296 mapped positives and 1,471 source ways. There are 210 positive source ways, so 100% precision at twenty is mathematically possible here. The low result cannot be explained by the positive-count ceiling seen on Michael or Laura. The selected family's mean full-location AP is 0.109, close to the 0.108 location-positive prevalence. This is also weak ranking performance. These are precision and ranking measurements against mapped exposure targets, not overall accuracy or verified emergency-route safety.

## What the evidence shows

The [complete queue with unobscured imagery](../../results/distinct_roads/review/queue_raw.png) shows the predesignated representative, top2_bce seed 2026. All twenty selections are included. Cyan outlines indicate the road masks; they do not contain flood targets. Each panel shows the middle crop of its location, not necessarily one of the two crops producing its score. All available crops for these twenty locations remain in the frozen evidence directory.

Rank 1 (OSM:938804307) and rank 3 (OSM:927948768) show narrow dark streets among red roofs, yet both have mapped target zero. Rank 8 (OSM:657673097) shows parked cars and visible street markings and also has mapped target zero. Rank 18 (OSM:38856857) includes a swimming pool beside the road. These are useful false-alarm inspection cases; they do not prove the model used roofs, shadows or the pool as its decision feature. Rank 4 (OSM:973024682), the only mapped hit for this seed, also shows a dark street. Its mapped target does not independently verify visible inundation or passability in this crop.

The broad validation-to-test failure is consistent with event/sensor/urban-appearance shift and with target mismatch. Neither explanation is established as the cause. Brazil uses model-assisted CEMS exposure extents with imagery about 8h36m earlier, whereas training includes direct CRASAR annotations and weak Germany road labels. Flood interiors and boundary exclusions reduce some ambiguity but cannot correct temporal, elevation or registration disagreements. This result warrants checking those assumptions before interpreting it as purely an encoder-capacity problem.

## What to do next

1. Audit a fixed, representative sample of mapped positive and clear road locations against acquisition-time imagery, geometry alignment, bridges and visible road conditions. Preserve the existing labels and scores. Record disagreements separately; do not repair this held-out benchmark and rerun it as an untouched test.
2. Build new training and development data with locally verified flooded-road labels, acquisition times and similar satellite urban imagery across several independent events. Include dark streets, shadows, rooftops, pools and wet-but-passable roads as reviewed development negatives where appropriate. Determine sample needs from event diversity and learning curves rather than an arbitrary image count.
3. Expand event-level validation beyond two events. Keep the twenty-distinct-road objective, selected-location label rule, matched random baseline and validation-only family selection. Reserve another event before any fitting. Existing Brazil, Valencia and every earlier test stay outside fitting and selection.
4. Once target/input consistency is established, compare MobileNetV3-Small against ResNet or EfficientNet with matched splits, pooling, initialization policy and compute budgets. These results do not establish that a larger encoder or longer training will solve the transfer problem. More GPU time alone is not the next justified intervention.

The practical research goal remains finding more genuinely flooded road locations per fixed analyst inspection budget than existing methods or random review on unseen events. The present experiment supports a validation benefit from localized pooling and reveals a serious limit to geographic transfer. It does not support an 80–85% deployment claim.

## Completion and preservation

Rutgers jobs 1362431 (development verification), 1362432 (nine GPU runs), and 1362433 (test comparison) all completed with exit code 0:0. GPU preflight confirmed an NVIDIA RTX A4500. Independent auditing checked all nine checkpoints and 31 rankings, fixed candidates/labels, selected-location queue counts, AP and validation-only checkpoint/family selection. All 4,105 earlier result files and all 22 previous checkpoints retain their hashes. The 212 published Brazil files were rechecked after this read-only review. No new inference, fitting or model selection was performed for the review.

See [full results](../results/DISTINCT_ROADS_RESULTS.md), [independent verification](../../results/distinct_roads/heldout/local_verification.json), and [reproducible review statistics](../../results/distinct_roads/review/analysis.json). Raw checkpoints and downloaded run histories remain under work/distinct_roads/rutgers/1362432 outside Git. Scientific sources, rankings, evidence and reports are tracked.
