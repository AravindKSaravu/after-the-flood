# Do the foundation-model gains transfer to new disasters? (Idalia and Valencia)

Completed **21 November 2026**.
- **Embeddings:** Rutgers iLab job **1368460** (RTX A4500). Label-free; `transfer_embed.py`.
- **Analysis:** local, `transfer_analysis.py`, which wrote its protocol before any event score.
- **Artifacts:** `results/transfer_ext/` (`protocol.json`, `metrics.json`, `*_predictions.csv`, `transfer_comparison.png`).

## Setup

- **No retraining:** every trained head was fitted on the **Germany** training roads, with settings chosen on Germany validation, then applied **unchanged** to two frozen events. Nothing was chosen using Idalia or Valencia.
- **Same inputs as the original model:** the same after-event crops, averaged per road.
- **Checks before any reporting:**
  - The original MobileNet model, recomputed from scratch, reproduced its frozen results exactly: Idalia 3/20, AP 0.138178; Valencia 2/20, AP 0.040368.
  - The refit Germany heads reproduced the Germany results.
- **Primary results, declared in advance:** the Germany-validation-selected probe (RemoteCLIP B/32 + logistic) and the 8-encoder rank ensemble. Zero-shot was secondary. Its fair representative is the variant Germany validation would choose (CLIP B/32, extended prompts).

| Event | Imagery | Labels | Roads (flooded) | Random 20 |
| --- | --- | --- | --- | ---: |
| Hurricane Idalia 2023 (Florida) | Drone orthomosaic, very high resolution | Human-reviewed road condition (CRASAR) | 321 (37) | 2.3 |
| Valencia DANA 2024 (Spain) | GeoEye satellite | Flood-extent map intersected with roads (CEMS); exposure proxy, not road inspection | 3,966 locations (61) | 0.3 |

## Results (flooded in first 20, AP, AP change vs original [95% bootstrap CI])

| Method | Idalia | Valencia |
| --- | --- | --- |
| Original CNN (MobileNetV3, Germany-trained) | 3/20, 0.138 | 2/20, 0.040 |
| **Primary:** RemoteCLIP B/32 probe (Germany-val-selected) | **11/20, 0.362**, +0.224 [+0.070, +0.401] ✔ | 1/20, 0.066, +0.026 [−0.010, +0.062] |
| **Primary:** 8-encoder ensemble | 0/20, 0.072, −0.066 [−0.161, −0.024] ✘ | **6/20, 0.120**, +0.080 [+0.025, +0.159] ✔ |
| Single encoder probes (original head), range | 0–1/20 (all ≤ original) | 0–7/20 (CLIP L/14, RemoteCLIP L/14, DINOv2: 7/20, significant gains) |
| **Zero-shot, chosen on Germany validation (no labels at all)** | **15/20, 0.736**, +0.597 [+0.416, +0.731] ✔ | 0/20, 0.014 ✘ |
| All 12 zero-shot variants, range | **12–20/20** (median AP 0.74) | 0–1/20 |

On Valencia, the 6–7 hits from the best probes cover only 2–3 *distinct* roads, because neighbouring segments of one road are correlated.

## What this shows

1. **Trained heads still don't transfer reliably.** The *same* Germany-trained model helps on one event and hurts on the other. The ensemble is significantly worse on Idalia and significantly better on Valencia. No single trained model was better everywhere. Foundation features don't solve domain shift on their own.

2. **On Idalia, language beats labels.**
   - Every zero-shot variant (12–20/20) beats every Germany-trained probe with the original head (0–3/20).
   - The flooded roads in Idalia's drone images *look like* "a flooded road". A text prompt encodes that general concept.
   - The Germany-trained heads learned Germany-specific cues: satellite resolution, SpaceNet labelling conventions, and what flooded and dry roads look like there. Those cues don't carry over to Florida drone imagery.

3. **On Valencia, zero-shot fails and the best trained probes help a little.** Valencia's labels come from a flood-extent map, not from visible water on the pavement. A labelled-flooded road may show no visible water at 0.3 m from a satellite. Zero-shot can only find what's visible. A trained head can partly learn the extent-label pattern, but only weakly: 2–3 distinct roads.

4. **The pattern matches the project's central lesson.** Performance on a new disaster depends most on **whether the labels describe what the image shows**:
   - Idalia: human labels on the same drone images, so the visual concept transfers.
   - Valencia: model-derived exposure labels, so visual models struggle.
   - Brazil (earlier audit): flood map made 8.5 h after the photo, below random.

   The model architecture is secondary to that match.

## Answers for Q&A

- **"Does it generalize?"** Partly, and it depends on the labels. With no flood labels at all, CLIP finds 15 of 20 flooded roads on a Florida hurricane event (12–20 across all variants), versus 3/20 for the original trained model. Germany-trained heads don't transfer consistently: one helps on Idalia (11/20) but not Valencia, and the ensemble shows the opposite pattern.
- **"So should you use zero-shot instead?"** For visible flooding in high-resolution imagery, it's a strong label-free baseline. When labels mean something other than visible water, like Valencia's flood-extent proxy, zero-shot fails. A deployable system would need a small amount of target-event labelling or human review. That's why the demo is an analyst inspection aid.
- **"Why did the trained head get worse than zero-shot?"** It overfits to the training event's visual and label distribution (a shortcut). Zero-shot relies on a general language concept learned from millions of image–text pairs.

## Caveats

- Two events: one drone, one satellite. These are case studies, not a general law.
- Zero-shot was a secondary analysis. The headline uses the Germany-validation-chosen variant and the full 12-variant range, never the best-on-Idalia variant.
- Idalia has 37 positives and Valencia 61 (2–3 distinct roads among the top hits). Bootstrap intervals cover only resampling within each event.
- The Idalia original-model score here is the original post-event logistic model. Earlier fine-tuned/FloodNet models on Idalia (0–3/20) are recorded in `INDEPENDENT_IDALIA.md`.
