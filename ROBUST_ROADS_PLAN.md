# Reviewed aerial road inundation: next experiment

**Current milestone:** see [completed AI review and GPU preparation](ROBUST_GPU_PREPARATION.md). All82development candidates now have AI decisions, with21usable train/5weak validation images in lockedAI-v3. The training-only12run package is locally verified and unsubmitted. Independent test truth remains unresolved. The initial proposal and human-review route below are retained for context; they must not be read as evidence that human verification or new-event evaluation occurred.

## Current state

Source research, a registered event partition, development QA, a local annotation tool, and four model implementations are complete. **New road labels have not been human verified; scientific retraining and new-event inference have not started.** A runnable Rutgers training package is not yet claimed. The next dependency is genuine road-label review, followed by the training/evaluation pipeline and its verification.

**Updated annotation route:** the user cannot judge road labels confidently and requested Codex assistance. Do not require them to sign off on labels they cannot assess. `robust_ai_review.py` now records contact-sheet triage of all 65 training candidates, native inspection of nine, and eight partial AI polygon drafts. They are explicitly AI annotations, not independently verified truth, and do not unlock the human-review freeze. The remaining 57 frames have no assigned target in this pass. These sparse interiors could seed a separately declared weakly supervised training arm; they do not establish complete pavement coverage or full-road recall. Validation and prospective test RGB remain unviewed in this AI development pass. The original human-review route below remains available for a qualified reviewer; independent evaluation truth is still required for a strong accuracy claim.

Perfection is not a scientifically supportable promise. The objective is to reduce both missed flooded-road pixels and false alarms on an unseen event, with honest uncertainty and human assessment. The output does not establish whether a road is safe, passable, or the fastest emergency route.

## Data and permissions

The new source is [AIFloodSense version 1](https://www.kaggle.com/datasets/cpanag/aifloodsense/versions/1), DOI **10.34740/kaggle/dsv/14253970**. Its [paper](https://www.mdpi.com/2072-4292/18/6/938) describes 470 aerial images covering 230 events. The published masks concern water, buildings, sky and background. **They do not label roads.** Publisher floodwater review must not be presented as independent review of our road annotations.

The 57,321,071-byte archive is pinned by SHA256 `36d526330d4c9bad9fb1f5d556e0d53a854626719300cd0b3be97976602fc172`. Source bytes and metadata are inventoried in `results/robust_roads/source_inventory.json`; the selected partition and its lock are in that directory. The archive README says CC-BY 4.0, while the Kaggle card says Attribution-NonCommercial 4.0. Retain both notices and use this material for noncommercial research; resolve the discrepancy before redistributing imagery. Raw imagery is excluded from Git.

| Role | Event group | Candidate frames |
| --- | --- | ---: |
| Training | California atmospheric rivers / Tulare Lake, 2023 | 38 |
| Training | Maiduguri, Nigeria, 2024 | 10 |
| Training | Trami / Kristine, Vietnam and Philippines, 2024 | 17 |
| Validation | Italy floods, 2023 | 11 |
| Validation | Slovenia floods, 2023 | 6 |
| Prospective untouched test | Daniel, Greece, 2023 | 15 |

These are **97 candidate frames**, not 97 verified flooded-road examples or independent roads. Related Trami/Kristine frames share a role. Potential Daniel-related Libya/Turkey/Bulgaria 2023 frames are embargoed. All other frames are unused. Publisher train/test folder names do not define our event split. Exact selected-image hashes are unique; human source review must still check near duplicates, repeated acquisitions, source identity and usable visibility. If an identity issue crosses roles, stop before fitting and version the partition; do not silently move images.

The model developer has not visually inspected Greece test images. The full archive is downloaded; this is not a claim that test bytes have never been accessed. Automated preparation checked hashes and dimensions. Human held-out annotation must be blind to model predictions and precede training.

## Road-label contract and annotation gate

The user selected continued aerial imagery with additional road-label review, rather than the FRED ground-camera viewpoint. `road_label_review.py` displays source RGB, event/source metadata and optional water overlay, with no model output.

1. Establish the road surface from the acquisition itself. Trace assessable road support; do not assume every floodwater region contains a road.
2. Mark visible inundation as flooded, visible unflooded road as clear, and uncertainty/occlusion as unknown. For a mixed road polygon, the publisher water intersection is allowed only after explicitly reviewing it. Separate polygons can correct water-mask disagreements in this new version.
3. Every candidate needs a reviewed or excluded decision, reviewer ID and source/coverage checks. Exclusions need reasons. An automated agent must not sign as a human reviewer.
4. Outside reviewed road support is ignore ID 255, not clear. Building/sky pixels are ignored in the water-intersection mode. Conflicting labels are rejected; unknown overrides known labels.
5. Each event must retain at least two positive images, two clear-road images and 2,000 pixels of each class. The prospective test needs at least five reviewed images. These are feasibility gates, not guarantees of statistical power or label reliability. If they fail, seek another source before training; never relax them after seeing model scores.
6. Freeze the labels, reviews, source hashes and event roles. `robust_labels.py` refuses to export targets without that freeze. Its manifests keep test separate from development.

This is a **single human review**, not two independent experts. An independent second reviewer is desirable for ambiguous surfaces and a stratified audit of accepted/excluded images. Record disagreements rather than calling uncertain labels perfect. Never inspect predictions to repair this test after scoring.

See `ROAD_LABEL_REVIEW_GUIDE.md` for the concrete reviewer handoff.

## Development-label findings

`robust_development_audit.py` checks six preselected Jiujiang training RGB/mask pairs, a local subset of 49 training masks, and three publisher-order Laura validation annotation examples. It does not load held-out imagery or predictions. SHA checks confirm the old inputs are unchanged.

- The six Jiujiang illustrations include clear asphalt/dirt roads, a muddy road labelled flooded, and an example with only **65 positive pixels out of 262,144 image pixels**. Small positive support can contribute little to an image-level batch unless supervised sampling is deliberate. The muddy-road example does not by itself prove the annotation wrong: a still image may not resolve water depth or source semantics.
- The Laura examples include clear standing water, a partially obscured roadside/driveway area labelled partial flooding, and a genuinely uncertain region marked not able to determine. Whole affected road corridors and visible water footprints have different meanings. Do not mix their target definitions without review.
- Old Laura cache metadata calls it train in a previous experiment; the latest pixel experiment reserves it for validation. The current study preserves that latest role. A legacy cache field must not return it to training.

The figures are `results/robust_roads/development_qa.jpg` and `laura_development_qa.jpg`. These observations motivate review, not causal proof of why Francine failed. Original labels, thresholds, checkpoints and published metrics remain unchanged. Unreviewed legacy corridor masks will not enter the primary new visible-inundation fit automatically.

## Bounded model study to implement after label qualification

`robust_model.py` provides RGB-only models. Ground-truth masks never enter forward inference. Twelve planned runs: four families times seeds 2026/2027/2028.

| Family | Purpose |
| --- | --- |
| MobileNetV3-Small, existing dense decoder | Matched reference on the new reviewed data |
| MobileNetV3-Small, U-shaped skip decoder | Isolate higher-resolution decoder benefit |
| ResNet-34, same skip decoder widths | Test a larger residual encoder |
| EfficientNet-B0, same skip decoder widths | Test an alternative capacity/compute tradeoff |

All new arms use ImageNet initialization and the same encoder update policy, frozen BatchNorm statistics, loss, inputs, augmentation, training budget and event roles. New dense-reference fine-tuning updates the encoder under this matched policy; it does not overwrite or exactly reproduce a historical run. The three skip decoders predict from stride-four features; the dense reference uses its earlier stride-eight features. CPU synthetic tests already cover gradients, output dimensions, reload equality and zero ignored-pixel gradient. They are not accuracy measurements and did not download pretrained weights.

Proposed common training settings, to lock in a machine-readable protocol before fitting: native-aspect 512-pixel crops; aligned geometric augmentation; mild RGB augmentation; equal-event/equal-source sampling with positive-support sampling confined to training; per-image masked BCE plus 0.5 Dice; AdamW encoder LR 1e-5 / decoder LR 1e-4; gradient clipping 1.0; up to 30 epochs, 3-epoch warm-up and cosine decay; early stopping after 6 epochs without validation improvement. Record native-to-input scale, crop support and duplicates. Do not interpret resized aerial pixels as known physical metres. Confirm actual GPU memory and timing with training-only smoke checks before setting the final batch size.

Primary new fit uses reviewed new training events. Previously held-out Germany, Louisiana, Idalia, Michael, Florence, Valencia, Brazil and Francine never enter fitting or selection. Old validation roles remain validation; any use for additional diagnostics is declared. The new validation macro score must not be overwhelmed by thousands of correlated Ian windows. Qualify the new labels before deciding whether any reviewed old training targets can be added as a separately registered auxiliary arm.

## Selection, metrics and new-event test

- Checkpoint and family selection use **macro event IoU at threshold 0.5** on the new validation events, with per-event precision and recall reported. Rank families by three-seed mean, retaining all seeds. Do not pick a seed from test performance.
- Select one shared operating threshold from validation only on the grid 0.05 through 0.95 in steps of 0.05: maximize macro F1 subject to macro recall at least 0.60 and each validation event recall at least 0.40. If no threshold qualifies, report that failure and retain 0.5 as a descriptive operating point. This is a validation goal, not an unseen-event recall guarantee.
- Report native reviewed-road-pixel TP/FP/FN/TN, precision, recall, IoU, F1, PR-AUC, fixed-0.5 and validation-chosen thresholds, plus per-image/per-event support and runtime. Pixel metrics apply only to reviewed support; they do not measure road discovery outside it.
- Report image-level failures, label uncertainty and acquisition/viewpoint differences. Confidence intervals must not treat millions of adjacent pixels as independent observations. Use source/acquisition groups where identity review establishes them; otherwise disclose image clustering and the single-event limitation.
- Freeze every new checkpoint, threshold, family choice and test candidate/label hash before held-out inference. Test all registered arms and fixed historical pixel models without refitting old models. Historical target definitions differ and must be disclosed.
- Reveal Greece scores once, independently audit counts, then freeze that evaluation. No test-driven label repair, checkpoint choice or threshold adjustment. Any later improvement needs another untouched event.

The dataset lacks geographic road identities. The user agreed to road-pixel precision/recall/IoU for this experiment. **Do not claim precision for 20 distinct roads or 20 independent rescues from these image patches.** A presentation demo should show reviewed road support, predicted inundation, missed pixels and false alarms with analyst confirmation, alongside event-specific results and runtime.

## Verification and remaining work

`results/robust_roads/historical_reference.json` protects **8,231** prior files, including all historical checkpoints. Source preparation, review checks, model checks and development QA all reverified it.

Completed: source search/qualification, pinned download, metadata-only split, blind annotation app with freeze/export gates, development figures, four architecture implementations and synthetic tests.

Remaining: real human road annotation/source review; feasibility and duplicate review; verified manifest export; locked training/evaluation protocol and complete tested Rutgers launcher; GPU runs; validation-only selection; untouched Greece inference; independent audit and frozen report. No improved accuracy is claimed yet.
