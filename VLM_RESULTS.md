# Vision-language foundation models vs the trained road ranker

Completed **21 November 2026**. Rutgers iLab job **1367532**, NVIDIA RTX A4500, torch 2.13.0+cu126, open_clip 2.32.0. Code: `vlm_probe.py`, launcher `rutgers_vlm.py`, job `vlm_ilab.sbatch`. Artifacts: `results/vlm_probe/{protocol,metrics,predictions}.json/csv`.

## Question

Can general-purpose vision-language models, trained on internet image–text pairs, find flooded roads?
- **Zero-shot:** text prompts only, no flood labels at all.
- **Linear probe:** the frozen VLM image embedding plus the *same* small head as the original model.

Both are compared with the original ImageNet MobileNetV3-Small pipeline on the frozen Germany split.

## Setup (identical to the original benchmark wherever possible)

- **Data:** the frozen manifest (hash checked against `results/manifest.jsonl`). 385 train / 207 validation / 233 test roads; the test set is the east longitude band, with 84 of 233 roads flooded. Inputs are the same 128-pixel before/after road crops, resized by each model's own preprocessing.
- **Encoders:** OpenAI CLIP ViT-B/32 (512-d) and Google SigLIP ViT-B/16 (WebLI, 768-d). Each crop embedding is L2-normalized and averaged per road and date.
- **Zero-shot score:** mean over a road's after-event crops of cos(image, mean "flooded road" prompt) − cos(image, mean "dry road" prompt). There are three fixed prompts per class (see `protocol.json`), with no tuning.
- **Probe:** `benchmark.fit_head`, the exact function behind the original model:
  - Train-only PCA to 64 components, then standardization, then logistic regression.
  - C ∈ {0.01, 0.1, 1, 10} chosen by validation AP.
  - "post" uses the after image only. "paired" uses [before, after, after − before].
- **Selection rule, registered before any test scoring:** the primary result is the probe variant with the best **validation** AP. The test was scored once, and every variant is reported.

## Results on the frozen Germany test (233 roads, 84 flooded)

| Method | Training labels | Val AP | **Flooded in top 20** | Test AP |
| --- | --- | ---: | ---: | ---: |
| Random 20 roads | — | — | 7.2 (expected) | 0.36 |
| Image-change baseline (original) | none (threshold rule) | — | 4 | 0.38 |
| **CLIP zero-shot** | **none** | 0.39 | **10** | 0.40 |
| **SigLIP zero-shot** | **none** | 0.37 | **11** | 0.41 |
| MobileNetV3 + logistic head (original) | 385 roads | 0.55 | **15** | 0.67 |
| **CLIP probe, post** (validation-selected primary) | 385 roads | **0.61** | **15** | 0.65 |
| SigLIP probe, post | 385 roads | 0.48 | **16** | **0.71** |
| SigLIP probe, paired | 385 roads | 0.37 | 15 | 0.64 |
| CLIP probe, paired | 385 roads | 0.29 | 9 | 0.49 |

**Paired bootstrap vs the original MobileNet** (2,000 resamples of the 233 test roads, seed 2026):

| Variant | AP difference [95% CI] | Top-20 hits difference [95% CI] |
| --- | --- | --- |
| SigLIP probe, post | +0.037 [−0.057, +0.120] | [−4, +4] |
| CLIP probe, post | −0.029 [−0.127, +0.066] | [−5, +4] |
| SigLIP zero-shot | −0.265 [−0.378, −0.135] | [−12, 0] |
| CLIP zero-shot | −0.270 [−0.387, −0.131] | [−11, +1] |

## What this means

1. **Zero-shot VLMs find flooded roads with no flood labels at all.**
   - 10–11 of 20 is about 1.5× random and 2.5× the hand-crafted change detector.
   - This comes purely from language supervision ("flooded road" vs "dry road").
2. **Zero-shot is still clearly below supervised training.** It scores 0.27 AP lower than the trained model, and that gap's confidence interval excludes zero. 385 labelled roads are worth a lot.
3. **VLM features with a tiny trained head match the CNN pipeline.**
   - The validation-selected CLIP probe ties at 15/20.
   - SigLIP gives the best test numbers (16/20, AP 0.71), but the bootstrap intervals include zero, so this is **not a significant improvement**. It was also not the validation-selected variant.
   - Honest summary: foundation-model features are **as good as, not better than,** the ImageNet CNN on this small benchmark.
4. **Adding the before-image hurt again.** Paired variants were worse for CLIP (9/20) and no better for SigLIP. That matches the original project finding: whole-crop temporal differences pick up illumination and resolution changes, not flooding.
5. **Validation and test disagreed about which encoder is best.** CLIP won on validation, SigLIP on test. With 207 and 233 roads from neighbouring regions, rankings between close models are noisy. This is why the selection rule was fixed in advance and every variant is reported.

## Caveats

- **Update (job 1367603, [FOUNDATION_RESULTS.md](FOUNDATION_RESULTS.md)):** this caveat was confirmed. With the correct QuickGELU configuration, the same CLIP B/32 weights reach 18/20 and AP 0.790, and CLIP L/14 reaches 19/20 (16/20 zero-shot with extended prompts). The GELU numbers below are kept as the record of job 1367532.
- The OpenAI CLIP weights were trained with QuickGELU activations, but the `ViT-B-32` config uses standard GELU (open_clip prints a warning). The CLIP numbers may slightly understate CLIP. It was not re-run after seeing test results, to avoid test-driven changes.
- The prompts were written once and never tuned. Prompt engineering on validation could raise zero-shot scores.
- One region and one event: this is the Germany split only. Transfer to new events was not re-tested with VLM features.
- Three failed setup attempts (jobs 1367472, 1367491, 1367503) and two script fixes (jobs 1367514, 1367520) happened before job 1367532. All of them stopped before any test score was computed.
- CLIP embeddings were also computed on the local CPU before the GPU run; they are cached in `work/vlm_probe/clip_vitb32.npz`. The reported results all come from the iLab GPU embeddings.

## One-line takeaway for the presentation

"With **no flood labels**, CLIP/SigLIP zero-shot already finds 10–11 flooded roads in 20 checks, 2.5× the classic change detector. With a small trained head on top, foundation-model features match our CNN at 15–16/20. The gains come from supervision, not from a bigger backbone."
