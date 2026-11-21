# Go/no-go: the prepared AI-v3 exploratory GPU study

Decision date: **21 November 2026**. Scope: the 12-run comparison registered in `results/robust_roads/gpu_v2/protocol.json`. That is four RGB segmentation families × three seeds, trained on the 21 AI-v3 training images and selected on the five AI-v3 validation images.

## Decision

**No-go. Do not submit the registered 12-run comparison yet.** The package, protocol and label locks stay frozen and unchanged, so the study can still be launched later. It becomes a go when the conditions under "What would change the decision" are met.

This decision is based on what the data can resolve, not on GPU cost. The planned runs are small. The problem is that their outputs could not answer the study's question, and running them would use up the only validation set in model selection.

## Evidence

All numbers come from `robust_go_no_go.py`, which writes `results/robust_roads/go_no_go/evidence.json`. The script first checks the AI-v3 label lock and the protocol's label hash. It then recounts every validation target from its PNG bytes and scores label-free reference predictors with the registered metric: flooded-class IoU per event at a 0.5 threshold, averaged over events. It does no training, loads no checkpoint and touches no test data.

### 1. Validation cannot tell road-level detection from image-level guessing

| Validation event | Images | Flooded regions | Clear regions | Flooded px | Clear px |
| --- | ---: | ---: | ---: | ---: | ---: |
| Italy 2023 | 3 | 1 (AIFS:109) | 2 (139, 140) | 560 | 1,312 |
| Slovenia 2023 | 2 | 1 (AIFS:111) | 1 (116) | 2,040 | 850 |

**Every validation image contains only one class.** In total there are five labelled regions: two flooded and three clear, covering 4,762 known pixels. Label-free reference scores under the registered selection metric:

| Reference predictor (no learning about roads) | Macro event IoU |
| --- | ---: |
| Predict every pixel clear | 0.00 |
| Predict every pixel flooded | **0.50** |
| One label per whole image, always the correct one | **1.00** |
| Same, but miss the one flooded image in either event | 0.50 |

Consequences:

- A model that only decides whether an image looks flooded can get a perfect selection score. A high score therefore cannot show that the model finds flooded *road pixels*.
- A mid-range score of about 0.5 is what predicting "flooded everywhere" already achieves.
- Each event has exactly one flooded region, so one region decides half of the macro score. The threshold rule ("every seed/event recall ≥ 0.40") is likewise decided by a single region per event.
- With five correlated regions there is no meaningful way to resample, so no confidence interval or family ranking can be supported. Choosing among 4 families × 3 seeds × up to 30 epochs on these regions mostly picks out noise.

### 2. Training supervision is narrow and almost always one class per image

- Of 21 training images, 16 contain only flooded support, 2 contain only clear support, and 3 contain both. All three mixed images are from California.
- Labelled regions: 19 flooded, 5 clear.
- California supplies **96.6%** of flooded training pixels. Maiduguri is one flooded-only image. Trami/Kristine is one flooded image and one clear image.
- The registered sampler draws events equally. About a third of batches therefore come from a single Maiduguri image with no clear support. The protocol already discloses this fallback; in practice it means memorizing that image.

This repeats the failure pattern found in the Francine audit: narrow positive diversity, which led to 84.8% of flooded-road pixels being missed on a new event. Running the study would not test a fix for that pattern.

### 3. No test stage exists

`new_test_qualification.json` still has `qualified_event = null` and `test_inference_allowed = false`. Even a clean result from this study could not support any claim about a new event. The Greece/Daniel 2023 packet has no reviewer.

## What the study would and would not show if run now

| Would show | Would not show |
| --- | --- |
| That the CUDA training path works at 512-pixel crops, batch 4 | Which of the four families is better |
| That the models can fit 21 sparse images | Road-level flooded detection, as opposed to image-level guessing |
| Runtime and memory figures | Transfer to any new event |
| | Any precision, recall or IoU usable as an accuracy claim |

Its cost would be using Italy/Slovenia for selection. Afterwards those images could no longer serve as a clean validation set for a better-designed study.

## What would change the decision

The registered study, or a newly registered successor, becomes a **go** when all of A–C hold. Any claim about accuracy also needs D.

**A. Validation that can resolve road-level differences**
- At least 3 acquisition groups/events, none used in training or in an earlier test.
- At least 30 flooded and 30 clear labelled road regions (distinct road stretches, not pixels), with at least 5 of each class per event. Rationale: with about 30 regions, the standard error of region-level recall near 0.5 is about 0.09, so differences of roughly 0.2–0.25 between families become visible. With one region per event they cannot.
- At least half of the validation images contain **both** classes, so image-level guessing cannot score highly.
- Labels made or checked by someone other than the source used to generate the training labels. This could be a qualified reviewer, or a published source with human road annotation.

**B. Training that is not one event and one class per image**
- Clear-road support in at least 2 events, and mixed-class images in at least 2 events.
- No single event above about 70% of flooded training pixels, or else the imbalance is registered as a stated arm and not left as a side effect.

**C. Metrics registered before training**
- Region-level recall and false-alarm counts alongside pixel IoU.
- The label-free references above reported on every validation result. A family can be recommended only if it clearly beats predicting "flooded everywhere" and does not depend on image-level guessing.

**D. A qualified test stage**, registered and frozen before any results are presented. Training may proceed without it, but no accuracy or transfer claim can be made.

## Recommended next steps, in order

1. **Pursue independent road truth.** This is still the bottleneck. Options: a qualified reviewer for the Greece/Daniel 2023 packet, or another verified aerial source found through the search criteria in `NEW_AERIAL_TEST_SEARCH.md`. Contacting anyone needs the user's authorization.
2. **Design a successor development set that meets A and B.** AIFloodSense is used up for this purpose: all 82 candidates are decided and 26 usable images remain. More support has to come from new sources. Alternatively, register a new arm that combines the legacy 4,863-crop corpus (Harvey FloodNet, Jiujiang) with AI-v3. That arm needs an explicit audit of each source's role and what its labels mean. It must never draw on former test events.
3. **Then register a successor protocol** in a new namespace (`gpu_v3/`), reusing the verified launcher, recovery and isolation code. Leave `gpu_v2/` as the frozen record of this no-go.

## Integrity

This decision changes no labels, protocols, packages, checkpoints or frozen results. After the evidence was written, `robust_sources.py verify` reported all 8,231 protected files intact. `gpu_v2/` and `ai_v3/` locks are unchanged. No Rutgers connection was made.
