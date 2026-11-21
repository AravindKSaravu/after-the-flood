# AI-assisted road labels and Rutgers GPU preparation

## What is finished

All **65 training candidates** and **17 development-validation candidates** have a completed AI review decision. The review used 1024×768 acquisition panels and selected individual native views. This is AI interpretation, not independent human road annotation.

The conservative, locked **AI-v3** target version retains:

| Role / event | Candidates | Images with usable support | Flooded road pixels | Clear road pixels |
| --- | ---: | ---: | ---: | ---: |
| Training: California 2023 | 38 | 18 | 165,520 | 15,104 |
| Training: Trami/Kristine 2024 | 17 | 2 | 2,000 | 1,475 |
| Training: Maiduguri 2024 | 10 | 1 | 3,855 | 0 |
| Validation: Italy 2023 | 11 | 3 | 560 | 1,312 |
| Validation: Slovenia 2023 | 6 | 2 | 2,040 | 850 |

**21 training images and five weak validation images** retain sparse road interiors. The other 44 training and 12 validation candidates supply no target and do not enter fitting/scoring. Unknown is 255, clear is 0, flooded is 1. Unmarked image pixels are never converted into clear-road negatives.

AI-v2 preserves the initial 25/5 support proposal and its QA figures. Inspection found vegetation/sign overlap in 218, 223 and 233; these entire proposed supports are removed in AI-v3. Explicit unknown polygons suppress sign/pole regions in 109 and 111. The final mask additionally keeps an AI flooded pixel only if the publisher water mask agrees, and keeps an AI clear pixel only if the publisher marks background. Disagreements become unknown, never the opposite class. This also removes the apparently clear road in 376, which conflicts with the publisher's water mask. Earlier drafts, annotations and locks are preserved.

This agreement filter reduces obvious conflicts but **does not verify the road interpretation or make either label source error-free**. Some images overlap geographically. Some countries contribute only one or two assessable images, and Maiduguri has no retained clear-road support. AI validation has only five images and 4,762 known pixels. Its scores cannot establish robust generalization, operational accuracy, complete road recall or precision for 20 distinct roads. Image patches do not provide geographic road identities.

Sources and decisions: `results/robust_roads/ai_v3/decisions.json`, `summary.json`, `labels_lock.json`, `verification.json`. The locked manifests and raw targets are under `work/robust_roads/ai_v3/`, excluded from Git. `robust_ai_labels_v2.py` and `robust_ai_labels_v3.py` reproduce each version; rerunning a frozen version refuses to overwrite it.

## New independent test: still unresolved

I did **not** find a qualifying public release with independently verified aerial flooded-road labels from an event not already used in this project. This is a search result, not a claim that no such data exist anywhere. See `NEW_AERIAL_TEST_SEARCH.md` and `results/robust_roads/new_test_qualification.json` for sources and rejection reasons.

Greece/Daniel 2023 remains a prospective, untouched candidate event. Its 15 RGB images have not been visually inspected by the model developer or used in fitting, selection or scoring. No AI road labels have been made for it. Downloading/hashing the image bytes is not visual model development.

A **blind independent-annotation handoff** is ready at `work/robust_roads/independent-review/Greece-Daniel-2023-blind-road-review.zip` (1,703,887 bytes; SHA256 `43b4c921bd237a12acc35a76a5efabf3f6ee9ff77dd9cc25cfdab9f080ed08f1`). It contains the 15 original images, publisher masks, pinned metadata/hashes and instructions for a qualified reviewer. It contains no model predictions, AI road labels, test scores or assumed flooded-road targets. No reviewer is assigned and no external message was sent. The user is not expected to certify annotations they cannot assess.

An independent reviewer must establish road support and uncertainty on the same acquisition, document identity/provenance and quality control, and remain blind to model output. Review feasibility and exclusions before test inference. If this source cannot supply enough flooded and clear roads, qualify another event using label/source quality alone. Never substitute old tests, ground-camera imagery, unreviewed road-water intersections or AI self-labelled test masks without changing and disclosing the research question.

## What the GPU package does

`rutgers_robust.py --prepare` builds an isolated **training-only** package. Current version is `results/robust_roads/gpu_v2/protocol.json`. The earlier unsubmitted preparation is retained in `results/robust_roads/gpu/` and `work/robust_roads/attempts/gpu-v1-upload.tar.gz`: checking saved Rutgers runtime records caught a PyTorch-version mismatch before submission. No failed Rutgers job was created.

Planned exploratory comparison: four RGB-only families × three seeds (2026/2027/2028), 12 runs:

- MobileNetV3-Small with the existing dense decoder, under the matched new encoder-update policy.
- MobileNetV3-Small with a stride-four U-shaped skip decoder.
- ResNet-34 with that skip decoder width.
- EfficientNet-B0 with that skip decoder width.

Common settings: ImageNet1K-V1 initialization, frozen BatchNorm statistics, native 512×512 training crops without aspect distortion, aligned rotations/flips, mild RGB brightness variation, masked per-image BCE + 0.5 Dice, AdamW (encoder LR 1e-5, decoder LR 1e-4, weight decay 1e-4), gradient clipping at 1.0, 3-epoch LR warm-up followed by cosine decay, batch size 4, 32 steps per epoch, maximum 30 epochs and patience 6. Events are sampled equally; within each selected event the sampler attempts equal flooded/clear source support. When an event has no clear support it explicitly falls back to its available class, a disclosed confounding limitation.

Native validation uses 512-pixel overlapping windows and mean-logit aggregation; each reviewed pixel contributes once after aggregation. Selection uses macro event IoU at 0.5 on **weak validation only**. Each seed retains its best validation epoch; a family is recommended from the three-seed mean, never an observed test score. One shared threshold is chosen from the locked validation grid using F1 and recall constraints; if none qualifies, 0.5 is descriptive only. Precision, recall, IoU, F1 and TP/FP/FN/TN accompany every validation result. No new test evaluator or test data are included in this package.

The package records initialization/checkpoint/source hashes, losses, per-image and per-event validation outcomes, runtime versions and GPU memory. It supports epoch-boundary recovery, skips completed immutable runs, streams actual Slurm logs, and downloads hashed selected checkpoints and metrics. Resume cannot restore a partly completed epoch; it restores the last complete epoch's optimizer, scheduler, scaler and RNG states. CUDA operations run with deterministic settings in warning mode, so bitwise cross-GPU reproducibility is not promised.

Remote work is isolated beneath `/common/users/aks291/after-the-flood/experiments/robust-ai-<protocol-hash>`. It never extracts code into the old project root or overwrites prior checkpoints. Historical files present on Rutgers are hashed before and after; local-only missing figures are explicitly counted as missing rather than falsely verified. All **8,231 protected local files** still match.

## Verification and current status

- All four families passed synthetic CPU training, native tiled validation, checkpoint reload and completed-run no-repeat checks.
- Interrupted/resumed synthetic CPU training matched uninterrupted final weights and selected validation outcomes.
- Unknown pixels have zero loss/gradient influence; 26 retained source/target masks passed palette, provenance, count and publisher-agreement checks.
- Scheduler ID parsing tolerates banners and cluster suffixes; ambiguous replies refuse duplicate submission. Explicit scheduler rejection recovery and artifact-path guards passed. Bash syntax passed.
- The final archive extracted and imported successfully in an isolated temporary directory; all **71 packaged files** matched their manifest. It contains 21 training RGB/target pairs and five validation pairs, **no test RGB or targets**.
- Saved Rutgers runtime: torch 2.13.0+cu126 / torchvision 0.28.0+cu126. Local CPU checks: torch 2.10.0 / torchvision 0.25.0. The new runtime recognizes both registered pairs and requires synthetic forward/backward checks for all four models at the actual 512-pixel batch size on the allocated GPU before scientific fitting.

**No new GPU job has been submitted, no experimental checkpoint has been trained, and no new-event precision has been measured.** These labels are appropriate for a bounded exploratory study, not a basis for claiming 80–85% reliable detection. Independent new-event ground truth remains the main unresolved requirement. I recommend securing that truth before spending GPU time on the full scientific comparison.

To reproduce preparation locally:

```powershell
& "C:/Users/aravi/OneDrive/Documents/Computer Science/Deep Learning/FP/.venv/Scripts/python.exe" "C:/Users/aravi/OneDrive/Documents/Computer Science/Deep Learning/FP/rutgers_robust.py" --prepare
```

The launcher also provides explicit `--submit`, `--resume` and `--retry-failed` modes for this exploratory training-only study. Submission requires interactive Rutgers authentication and a host key already present in `known_hosts`; the default command performs preparation only. Do not expect an independent event-test report from this launcher. A separately registered and qualified test stage is still needed.
