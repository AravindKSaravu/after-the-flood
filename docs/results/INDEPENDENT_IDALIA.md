# Independent Florida evaluation

The 80–85% Germany validation precision did **not** transfer to the new Florida area. FloodNet-assisted checkpoints found 0, 3, and 2 labeled flooded roads in their first 20 checks: 0%, 15%, and 10% precision. Their mean was 8.3%, versus 81.7% on the Germany validation area used for checkpoint selection. This is evidence of poor transfer in this test, and the model is not ready for operational road inspection prioritization.

## New area and frozen protocol

The test uses Steinhatchee River, Florida, after Hurricane Idalia on August 30, 2023. It is separate from Germany, Louisiana East, and the Texas Hurricane Harvey imagery used for FloodNet auxiliary training. The [CRASAR-U-DROIDs dataset](https://huggingface.co/datasets/CRASAR/CRASAR-U-DROIDs/tree/5b7d32ca39ec441edcf79390c04ff61a34763417) supplies the aerial orthomosaic, road lines, human flooding polygons, and road-alignment adjustments. Data and derived crop illustrations are attributed to CRASAR under CC BY 4.0. See the [road-assessment source repository](https://github.com/CRASAR/CRASAR-U-DROIDs-RDA) for the dataset's methods and publication.

The earliest dated published Idalia road scene was chosen before inspecting its target annotations or model scores. Dataset revision, all ten checkpoint hashes, candidate rules, 0.3 m/pixel resampling, road score aggregation, and the 20-check budget were recorded in [protocol.json](../../results/independent_idalia/protocol.json) before label inspection. No model was trained, selected, calibrated, or tuned on this area. Seed 2026 was the original primary FloodNet checkpoint; all three previously trained seeds are reported, with no new winner selection.

Of 347 source road lines, 321 were eligible; 37 were labeled flooded (11.5%). Twenty-three roads intersecting unknown annotations and three without sufficiently valid image crops were excluded. The shared model inputs contain 1,005 crops. A random selection of 20 roads would find 2.31 flooded roads on average under these labels.

The published alignment method applies the displacement of the nearest alignment-vector start to each OSM road vertex. The aligned line receives a positive target if any nonzero length intersects a partial or total flooding polygon. Other damage without flooding counts as negative for this task. Unknown overlap excludes the entire source road. Roads outside damage polygons use the publisher's default clear-road class. These rules are explicit in [schema_decisions.json](../../results/independent_idalia/schema_decisions.json).

This evaluation changes geography, event, image source, and annotation scheme together. Aerial imagery and different road units make it a transfer stress test, rather than an isolated measurement of geographic shift in satellite imagery. It does not establish performance across all Florida or all future floods. Only post-event models can be assessed with these inputs; paired models require corresponding before-event images.

## Results

All models ranked the same 321 unique source road lines with one 20-road budget per model. Precision at 20 is the fraction of those checks labeled flooded. Average precision (AP) measures the ranking across all 321 candidates. Neither metric is overall binary classification accuracy.

| Model | Seed | Flooded found / 20 | Precision at 20 | AP |
| --- | ---: | ---: | ---: | ---: |
| Original frozen encoder + logistic head | — | 3 | 15% | 0.138 |
| Germany-only fine-tuning | 2026 | 1 | 5% | 0.096 |
| Germany-only fine-tuning | 2027 | 0 | 0% | 0.085 |
| Germany-only fine-tuning | 2028 | 1 | 5% | 0.093 |
| Frozen encoder + neural head | 2026 | 1 | 5% | 0.089 |
| Frozen encoder + neural head | 2027 | 1 | 5% | 0.088 |
| Frozen encoder + neural head | 2028 | 1 | 5% | 0.093 |
| FloodNet-assisted fine-tuning | 2026 | 0 | 0% | 0.133 |
| FloodNet-assisted fine-tuning | 2027 | 3 | 15% | 0.161 |
| FloodNet-assisted fine-tuning | 2028 | 2 | 10% | 0.127 |

| Training group | Germany validation mean precision at 20 | Independent Florida mean precision at 20 |
| --- | ---: | ---: |
| Germany-only fine-tuning | 73.3% | 3.3% |
| Frozen encoder + neural head | 73.3% | 5.0% |
| FloodNet-assisted fine-tuning | 81.7% | 8.3% |

FloodNet improved the mean over Germany-only fine-tuning by one flooded road per 20 checks in Florida. It did not beat the original model's 15% precision, and its mean precision was below the 11.5% flooded prevalence. Mean FloodNet AP was 0.140 versus 0.091 for Germany-only fine-tuning and 0.138 for the original model. These are weak ranking results. Seed repeats share the same scene and road labels; they are not three independent geographic replications, and their 60 combined picks must not be treated as 60 independent checks.

The original Germany test and Louisiana East scores remain historical references on different candidates. They were not rerun or pooled with this test. Previous Germany validation results remain development estimates because they selected checkpoints.

## What the crops show

![Aligned Florida model inputs and diagnostic cases](../../results/independent_idalia/error_cases.jpg)

The cyan overlays were added only for review; the networks received the RGB crops shown on the left. Examples were selected deterministically from saved rankings: the first two false alarms and first two flooded misses from seed 2026, followed by previously unshown hits from seed 2027. Each illustration uses the middle retained crop of that road. A road's label describes its full source line and may not be visible in every crop.

- `28e586485074ff8ac7d428c00e869ebf`: FloodNet seed 2026 ranked this clear, shadowed paved road first. The original model ranked it seventh. Visible asphalt, markings, and surrounding vegetation attracted high scores despite the negative flooding annotation.
- `17a2d34c56090de336862f3ad60a37ee`: another clear paved road, ranked second by FloodNet seed 2026. This is a false alarm under the published annotations.
- `37a0f2511f892a9598550882c75505c4`: a short, partially flooded road piece near a flooded junction. The original model ranked it fifth. FloodNet seed 2026 ranked it 30th and missed the budget; seed 2027 ranked it third and caught it.
- `bd41aaf05cbd8305ed90bfbb96a6734c`: the original ranked this flooded piece second. FloodNet seed 2026 pushed it to 43rd; seed 2027 recovered it at 15th.
- `2ec0109fd8dc6858ec1bd32430f7326f`: seed 2027 added a flooded segment at rank 13 that the original missed at rank 41. That gain was offset by dropping another original flooded pick, leaving both models at 3/20.

Some illustrated positives are very short and clustered around the same junction. They are valid source road units under the predeclared protocol, but the dependence between them limits statistical interpretation. See [all shortlist differences](../../results/independent_idalia/seed_summary.json), [full source-road manifest](../../results/independent_idalia/manifest.json), and [pre-score alignment QA](../../results/independent_idalia/alignment_qa.jpg).

The evidence is consistent with a model using paved-road appearance and surrounding context as shortcuts, with unstable prioritization of localized flooding. Whole-crop pooling, averaging scores over a road, acquisition differences, and limited event diversity are plausible contributing factors. This test does not isolate their causal effects. It does not prove that insufficient sample count alone caused the failure, or that more GPU time would fix it.

## What to do next

1. Keep this Florida evaluation frozen as a completed test. Do not train on its images or tune crop size, thresholds, model selection, or aggregation using its scores.
2. Build a separate multi-event training collection with harmonized flooding labels and road units. Use distinct events and places for training and validation; exclude this Idalia area, Germany holdout, and Louisiana East from all development data. Count independent roads and events in addition to correlated image patches. CRASAR's other disaster scenes are a candidate source, subject to an overlap audit before use.
3. Compare a road-focused model with the present whole-crop baseline, and explicitly test scale matching and aggregation on development events. Train against hard negatives such as clear asphalt, shadows, wet-looking pavement, and water adjacent to a clear road. Use event-balanced sampling rather than letting a single large patch collection dominate.
4. Select the next model using performance across several untouched development events. Then evaluate it once on another predesignated fresh event, including a satellite test if satellite road assessment remains the deployment goal. Report precision at 20, recall, AP, and spatially grouped uncertainty. Preserve source-ID and geography separation.

The research goal remains to find more truly flooded roads within a fixed inspection budget after a new flood. Success requires a stable gain on unseen events over the original model and a prevalence baseline. Larger and more varied labeled data is the next priority; additional training epochs on the same Germany/FloodNet material have not demonstrated robust transfer.

## Reproduction and verification

Source files are pinned and SHA-256 verified; the 553 MB raster, crop cache, and model checkpoints stay outside Git. Downloaded checkpoints use the paths recorded in the protocol.

```powershell
.\.venv\Scripts\python fetch_idalia.py
.\.venv\Scripts\python analyze_idalia.py
.\.venv\Scripts\python review_idalia.py
```

The analysis command reads saved predictions and verifies all ten full rankings and top-20 exports, labels, AP, source checkpoint hashes, and 3,860 pre-existing result-file hashes. [audit.json](../../results/independent_idalia/audit.json) also records every input crop hash. All historical result bytes and model checkpoint hashes matched their reference.

For a clean-room rerun, copy the project and inputs to a separate directory, retain `protocol.json`, `historical_reference.json`, and historical results, and remove only the new evaluation outputs from that copy. Run `independent_idalia.py --stage prepare`, then `independent_idalia.py --stage score`. Both commands refuse to overwrite their frozen manifest or metrics. Keep the published evaluation unchanged. Inference ran locally on CPU; no additional Rutgers training was submitted.

[Metrics](../../results/independent_idalia/metrics.json) · [Seed comparison](../../results/independent_idalia/seed_summary.json) · [Evaluation directory](../../results/independent_idalia)
