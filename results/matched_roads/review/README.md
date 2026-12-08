# Francine road-pixel result review

Fine-tuning increased mean precision by 6.3 percentage points, but recall and IoU did not improve on average. This is weak geographic transfer, not a reliable flooded-road detector.

| Family, three-seed mean | Precision | Recall | Flooded-road IoU | F0.5 |
| --- | ---: | ---: | ---: | ---: |
| frozen | 24.5% | 10.7% | 7.8% | 18.9% |
| tuned | 30.8% | 9.3% | 7.5% | 20.2% |

![Frozen versus tuned](comparison.png)

The tuned family misses 90.7% of annotated flooded-road pixels and 69.2% of its flagged road pixels are labelled clear, averaged across seeds. The 50% validation recall constraint did not transfer to the new event.

All 3,750 images were scored at the six preselected thresholds. There are 15,032,086 flooded and 216,745,835 clear labelled road pixels (6.49% positive). An always-clear classifier would have 93.5% accuracy while finding no flooded pixels; overall accuracy is therefore a poor headline. The tuned mean pixel accuracy is 92.7%.

Validation also differed substantially by event: tuned mean precision/recall were 24.8%/53.3% on Ian and 83.1%/66.5% on Laura. The difference predates Francine testing and supports investigating event/annotation/scale shifts. This experiment does not isolate their causal contributions.

The saved fixed-ID evidence includes img_dir/train/00050.png: publisher labels mark the curved path flooded, while tuned 2026 marks much of it clear. Visual appearance alone does not adjudicate that label. This is a model–publisher disagreement, not a corrected target. The publisher train/val folder names have no fitting role: both folders belong to this complete held-out event.

Next: preserve Francine outside all future fitting/selection; audit image-specific development targets and annotation conventions, expand independent event validation, and compare physical scale and validation calibration on development data. A stronger encoder is a controlled later comparison, not an established fix. Use another untouched event for any revised model test. Do not lower the Francine threshold to claim an improved frozen result.

Metrics are conditional on supplied road-labelled pixels, not automatic road extraction, road passability, twenty distinct roads or satellite deployment. Earlier precision-at20 values have different units and cannot establish an 80–85% pixel-precision target. Three seeds reuse one test event; pixel counts are correlated observations, not independent roads.

Frozen native labels and packed binary predictions are retained locally under ../heldout and work/matched_roads/rutgers/1364923. Git stores their hashes, prediction indices, metrics and selected evidence; large packed outputs and source masks are excluded from Git. Run analyze_matched.py --job 1364923 --verify-only with the retained local files to reconstruct all six confusion matrices independently.
