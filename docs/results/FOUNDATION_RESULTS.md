# Extended foundation-model comparison: "why didn't you try X?" answered with measurements

Completed **21 November 2026**.
- **Embeddings:** Rutgers iLab job **1367603** (RTX A4500, torch 2.13). Label-free; `foundation_embed.py`.
- **Analysis:** local, `foundation_analysis.py`, which wrote its protocol before scoring.
- **Artifacts:** `results/foundation_ext/` (`protocol.json`, `metrics.json`, `predictions.csv`, `encoder_comparison.png`, `label_efficiency.png`).

## How the comparison was kept honest

- **Same data as everything else:** the frozen Germany split, 385 train / 207 validation / 233 test roads, with 84 flooded test roads. Same 128-pixel crops and the same top-20 metric.
- **No labels on iLab.** iLab only computed image and text embeddings. All fitting happened locally.
- **Rules fixed before scoring:** the full variant list and the selection rule were written to `protocol.json` before any test score was computed.
- **Reproduction checks had to pass first:** the analysis re-derived the original MobileNet result (15/20, AP 0.674) and the earlier CLIP zero-shot result (10/20) exactly.
- **Validation-only choices:** every hyper-parameter and the **final model** were chosen on validation AP alone, and all 67 variants are reported. With this many variants, the single best *test* number is optimistic and is **not** claimed as the result.

## Headline

| | Flooded in top 20 | Test AP | vs original AP [95% bootstrap CI] |
| --- | ---: | ---: | --- |
| Random 20 roads | 7.2 | 0.36 | — |
| Pixel-change detector | 4 | 0.38 | — |
| Original: MobileNetV3 + logistic head | 15 | 0.674 | reference |
| **Validation-selected final:** RemoteCLIP B/32 + logistic | **17** | **0.759** | +0.085 [−0.005, +0.175] (borderline) |
| **No-selection ensemble:** rank-average of all 8 encoder probes | **17** | **0.786** | **+0.112 [+0.040, +0.175] (significant)** |
| Fusion of all encoders + logistic | 16 | 0.783 | **+0.109 [+0.032, +0.178] (significant)** |
| CLIP L/14 + logistic | 19 | 0.810 | **+0.136 [+0.046, +0.215] (significant)** |
| Mean of the 7 foundation encoders, original head | 17.3 | 0.734 | — |
| Best zero-shot: CLIP L/14, extended prompts, **no labels** | **16** | 0.51 | — |

**Bottom line:**
- Modern foundation-model features raise AP from **0.67 to about 0.76–0.79**, finding 17–19 flooded roads in 20 checks instead of 15.
- The improvement is **statistically supported** for the ensemble, the fusion and CLIP L/14.
- The validation-selected single model is borderline, because its confidence interval just touches zero.

## Per encoder (same original head; best validation-chosen head; zero-shot; before+after)

| Encoder | Pretraining | Probe (orig. head) | Best-val head | Zero-shot base → extended prompts | Paired (before+after) |
| --- | --- | --- | --- | --- | --- |
| MobileNetV3-Small | ImageNet classification | 15/20, 0.674 | 17/20, 0.680 | — | 10/20, 0.476 |
| CLIP B/32 (GELU, as run in job 1367532) | 400M web image–text | 15/20, 0.645 | 18/20, 0.734 | 10 → 11 /20 | 9/20, 0.490 |
| **CLIP B/32 (QuickGELU, correct)** | same weights, correct activation | **18/20, 0.790** | 19/20, 0.788 | 10 → 12 /20 | 12/20, 0.564 |
| **CLIP L/14** | 400M web image–text, ~4× larger | **19/20, 0.801** | 19/20, 0.810 | **13 → 16 /20** | 14/20, 0.603 |
| SigLIP B/16 | WebLI image–text, sigmoid loss | 16/20, 0.711 | 18/20, 0.786 | 11 → 11 /20 | 15/20, 0.635 |
| RemoteCLIP B/32 | CLIP further trained on remote-sensing captions | 18/20, 0.718 | 17/20, 0.759 | 9 → 6 /20 | 14/20, 0.598 |
| RemoteCLIP L/14 | same, large | 16/20, 0.727 | 16/20, 0.746 | 8 → 7 /20 | 17/20, 0.701 |
| DINOv2 B/14 | self-supervised, 142M curated images | **19/20, 0.743** | 17/20, 0.681 | — (no text) | 14/20, 0.618 |

**Heads, averaged over the 8 encoders (test AP):**

| Head | Test AP |
| --- | ---: |
| RBF-SVM | 0.759 |
| Logistic, no PCA | 0.751 |
| PCA-64 logistic (original) | 0.726 |
| Class-balanced logistic | 0.717 |
| MLP | 0.699 |

**Label efficiency** (fixed logistic head, 20 random subsets per size; see `label_efficiency.png`):

| Training roads | MobileNetV3 test AP | CLIP B/32 QuickGELU | RemoteCLIP B/32 | SigLIP B/16 |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 0.42 | 0.56 | 0.58 | 0.56 |
| 64 | 0.59 | 0.67 | 0.69 | 0.65 |
| 128 | 0.59 | 0.76 | 0.72 | 0.71 |
| 385 | 0.65 | 0.78 | 0.75 | 0.77 |

Foundation encoders reach MobileNet's full-data quality with about **64 labelled roads, roughly 6× fewer labels**.

## Answers to likely professor questions

**"Why didn't you use a bigger model?"**
We did: CLIP ViT-L/14 is about 4× larger than B/32.
- **With labels:** 19/20, AP 0.80 vs 18/20, 0.79 for B/32. That's a small gain.
- **Zero-shot:** the larger model helped clearly, 16/20 vs 12/20.
- **But not always:** RemoteCLIP L/14 was *worse* than RemoteCLIP B/32.

Size helps when there are no labels. With 385 labels, the choice of pretraining matters more than size.

**"Why not a remote-sensing foundation model?"**
We tested RemoteCLIP, which is CLIP further trained on satellite and aerial captions.
- **Probe:** 0.72–0.76 AP. Good, and it was the validation-selected final model, but not better than generic CLIP with the correct configuration (0.79–0.80).
- **Zero-shot:** worse (6–9/20). Its caption vocabulary covers land-use categories, not floods.

Domain pretraining isn't automatically better. It depends on whether the domain captions cover the concept.

**"Why not self-supervised features like DINOv2?"**
DINOv2 B/14 reached 19/20 and AP 0.74 with the original head, without any language supervision. It works, but language-supervised CLIP was slightly better on AP.

**"Did you try prompt engineering?"**
Yes. A fixed 8-prompt set was written before scoring.
- It helped CLIP L/14 (13 → 16/20) and CLIP B/32 (10 → 12/20).
- It did nothing for SigLIP and hurt RemoteCLIP.
- Zero-shot still trails a trained probe by about 0.25–0.3 AP. Labels matter.

**"Why a linear head? Did you try an MLP or SVM?"**
Yes. An RBF-SVM and logistic regression without PCA were best on average (0.76 / 0.75 AP). The MLP was worst (0.70): with 385 training examples, extra capacity overfits. Class-balancing gave no gain, because ranking metrics don't depend on the decision threshold.

**"Why not combine models?"**
- **Fusion:** joining all encoder features scored AP 0.783–0.789.
- **Rank ensemble:** averaging the rankings of all 8 probes scored AP 0.786. It needs **no model selection**, and its improvement over the original has a confidence interval that excludes zero. It's the most defensible "better" result.

**"Why not use the before-image too?"**
Every encoder was tested with [before, after, after − before].
- It was **worse than the after-image alone on AP for all 8 encoders**, by −0.03 to −0.23.
- It found fewer flooded roads for 7 of 8. The exception, RemoteCLIP L/14, found 17 vs 16 but still had lower AP.
- Whole-crop before/after differences are dominated by lighting, season and resolution changes. That's the same finding as the original project.

**"Why not fine-tune the network end to end?"**
Measured earlier (`DATA_EXPERIMENTS.md`): on the same Germany validation set, fine-tuning the CNN's last blocks averaged 14.67/20 over 3 seeds, the same as the frozen-encoder control (14.67/20). With about 400 labelled roads, fine-tuning adds overfitting risk without adding hits. Better frozen features gave the larger gain here.

**"Did the configuration details matter?"**
Yes. The OpenAI CLIP weights were trained with QuickGELU activations. Running them with standard GELU (job 1367532) gave 15/20, AP 0.645. The correct QuickGELU configuration gives **18/20, AP 0.790**: same weights, one activation function. This confirmed the caveat recorded in `VLM_RESULTS.md`.

**"Can validation pick the best model?"**
Only partly. Validation AP (central Germany) correlated weakly with test AP (east Germany): CLIP QuickGELU had validation 0.49 but test 0.79. With roughly 200 roads per region, model ranking between close models is noisy. That's why the selection rule was fixed in advance, every variant is reported, and the selection-free ensemble is the safest claim.

## Caveats

- Germany only for the numbers above. **Transfer was then tested** on Idalia and Valencia ([TRANSFER_RESULTS.md](TRANSFER_RESULTS.md)): Germany-trained heads transfer inconsistently, while zero-shot finds 12–20/20 on Idalia but fails on Valencia.
- 67 variants were scored on one test set. The best single test value (20/20, CLIP L/14 + SVM) is selection-biased and not claimed.
- The label curve uses a fixed, untuned head and is descriptive.
- Bootstrap intervals resample test roads only. They don't capture region-to-region variation.

## One-line takeaway for the presentation

"Swapping the ImageNet CNN for foundation-model features, with the same small head, raises held-out AP from 0.67 to about 0.78, finding 17–19 flooded roads in 20 checks instead of 15. A selection-free ensemble's gain is statistically significant. CLIP L/14 finds 16 of 20 with **no labels at all**, and foundation features need about 6× fewer labels."
