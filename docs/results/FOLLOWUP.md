# Why paired imagery lost five flooded roads

The original east Germany evaluation ranked 233 eligible roads, including 84 labeled flooded. The two deep models shared just five of their top 20.

| Shortlist membership | Segments | Flooded | Unflooded |
| --- | ---: | ---: | ---: |
| Both | 5 | 4 | 1 |
| Post-event only | 15 | 11 | 4 |
| Paired only | 15 | 6 | 9 |
| Neither | 198 | 63 | 135 |

The paired model replaced 11 flooded roads with six flooded roads. Across the full ranking, 52 of 84 flooded roads moved down, and the median flooded road lost 19 positions. The median unflooded road gained 10 positions. These counts use the published labels and the original scores.

## What the crops show

- **Flooded `way/847401779`, post rank 6 → paired rank 228.** Both windows show darker, sharper structures before and a softer tan-gray scene after. The altered appearance extends beyond the marked road. This is consistent with useful post-event evidence losing influence when the model represents both dates together.
- **Flooded `way/847402173`, 9 → 75.** The after image has pale surfaces along and beside the road. Its 14 windows become one mean vector per date. That averaging can dilute evidence confined to part of the road.
- **Unflooded `way/847402022`, 179 → 3.** The two after windows are darker across the scene and the road is hard to see. **Unflooded `way/847406367`, 32 → 2,** shows the opposite brightness shift and softer texture. These examples point to sensitivity to changes in the scene around the road. The imagery does not establish the cause of the brightness differences.
- **Flooded `way/847406371`, 94 → 1.** The earlier image provides a clearer view of nearby features before the scene changes. The paired model recovered six flooded segments outside the post-event shortlist, illustrating where the paired ranking helped in this run.

All held-out candidates used post-event imagery with native pixels about 1.66 times wider than the pre-event pixels. Warping makes the grids coincide and leaves the dates with different effective detail. Thirteen roads had at least one crop with 5% or more post-only exact-black pixels, consistent with black fill in visible edge cases. Only one of the 15 paired-only roads met that threshold, and it was flooded. The black edges are an input-quality issue. The saved crops do not implicate them in the nine false positives added to the paired shortlist.

The original model compressed the before, after, and difference vectors together through PCA, with both dates pooled across the whole crop. This gives broad scene changes a path into the ranking and can change how much of the post-event signal survives projection. The images and rankings support this as a plausible failure mode. They cannot isolate what the classifier used for a specific road.

[Displaced flooded roads](../../results/followup/paired_misses.png) · [Added false positives](../../results/followup/paired_false_positives.png) · [Paired-model gains](../../results/followup/paired_gains.png) · [All rank changes](../../results/followup/rank_diagnostics.csv)

## Development experiment

The follow-up keeps an explicit post-event feature branch. It adds MobileNet features weighted toward a 12 m road corridor and RGB statistics within 4 m of the road, with separate train-fitted projections and stronger regularization on temporal change. The resolution-matched variant also masks suspected black fill on both dates and applies a metadata-guided low-pass filter to the finer date in the temporal branch.

All feature fitting uses the original training partition. The same-resolution-regime variants fit on 228 of its 385 roads, using the image resolution observed in validation as a label-independent filter. The other 157 training roads used a finer post-event raster. Every validation road used a coarser post-event raster. Configuration selection uses flooded roads found in 20 checks on the original 207 validation roads, with average precision as the tie-breaker. The original east Germany predictions were read for diagnosis. The revised candidates were scored only on development data, and the original split, prediction files, and metrics were verified by SHA-256.

### Validation results

| Method | Flooded found in 20 | Precision at 20 | Recall at 20 | Average precision |
| --- | ---: | ---: | ---: | ---: |
| Original post-event | 12 | 60% | 27.9% | 0.546 |
| Original paired | 6 | 30% | 14.0% | 0.310 |
| Road-focused post-event | 12 | 60% | 27.9% | 0.532 |
| Post-event with global change | 12 | 60% | 27.9% | 0.549 |
| Post-event with road-focused change | 13 | 65% | 30.2% | 0.527 |
| **Road-focused paired with matched image detail** | 13 | 65% | 30.2% | 0.528 |
| Road-focused paired with more temporal weight | 11 | 55% | 25.6% | 0.482 |
| Post-event trained in matching resolution regime | 13 | 65% | 30.2% | 0.474 |
| Paired trained in matching resolution regime | 12 | 60% | 27.9% | 0.461 |

The selected candidate found 13 of the 43 flood-labeled validation roads in 20 checks. Road-focused pairing with and without detail matching found the same number. Matching improved AP from 0.527 to 0.528, a marginal difference. Increasing the temporal weight reduced shortlist yield to 11, and fitting the matched paired head on only the matching regime reduced it to 12. These ablations support keeping the post-event branch prominent. They do not isolate the source of individual held-out errors.

The original post-event model had higher overall AP than the selected candidate, 0.546 versus 0.528. When each validation strip was ranked separately with a budget of 20, the selected candidate found 13 in central-west and four in central-east. The original post-event model found 13 and five. Two development roads had no valid temporal coverage after black-fill masking. They stayed in the candidate set with the original post-event features and zero temporal-change input.

This candidate was chosen on validation, so 65% is a development estimate. The original post-event result of 15 out of 20 remains the strongest measured result on the frozen east Germany holdout. Establishing the revised model's precision requires an untouched area.

[Validation metrics](../../results/followup/development_metrics.json) · [Validation scores](../../results/followup/development_predictions.csv) · [Frozen audit and hashes](../../results/followup/holdout_audit.json)

### Reproduce

```powershell
.\.venv\Scripts\python followup.py all --threads 4
```

Run this after the original pipeline has produced its manifest, crops, embeddings, and saved predictions. The outputs are under `results/followup/`. The fitted development head and feature caches are under `work/followup/`.
