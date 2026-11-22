# Presentation story: what to present and why it is enough

Decided **21 November 2026**. Goal: a final deep-learning course project presentation (max 3 slides, 3 minutes) at the instructor's standard, not an operational system.

## Verdict: present what we have; stop searching for new data

The class decks reviewed (Nov-20 day-1 folder) are typically 1–3 slides. Each has one problem, one model, and a headline number against a baseline, often on synthetic or single-source data. This project already exceeds that bar:

- Real aerial imagery from multiple disasters.
- Pretrained CNN encoders with GPU fine-tuning.
- Frozen held-out tests and external events never used in training.
- Seed repeats and random/naive baselines.
- An honest failure analysis.

No new data, labelling or GPU training is needed for the presentation. The no-go on the sparse AI-v3 study ([ROBUST_GO_NO_GO.md](ROBUST_GO_NO_GO.md)) stands. It was a research extension, not a requirement for the course.

## Headline numbers (all from frozen result files)

The task: given a budget of **20 road inspections** after a flood, rank known roads so that as many of the 20 as possible are actually flooded.

| Test (never used for fitting) | Our model | Baseline(s) | Random 20 | Source |
| --- | --- | --- | --- | --- |
| Germany 2021, held-out east band, 233 roads (84 flooded) | **15/20 (75%)**, AP 0.67 | Pixel-change baseline 4/20, AP 0.38 | 7.2/20 | `results/metrics.json` |
| Louisiana 2021, new region and new event, 2,704 roads (558 flooded), no retraining | **12/20 (60%)** revised paired; 11/20 original | — | 4.1/20 | `results/louisiana/metrics.json` |
| Valencia 2024, new event, 3,966 road segments (61 flooded, 1.5%) | **18, 18, 19 /20 (91.7%)** road-focused, 3 seeds | Global-context model 85.0% | 0.31/20 | [VALENCIA_RESULTS.md](VALENCIA_RESULTS.md) |
| Hurricane Michael 2018, 282 roads (6 flooded; best possible 6/20) | **3, 3, 2 /20** road-focused | Global-context 1, 0, 1 /20 | 0.43/20 | `results/multievent/heldout/metrics.json` |

| Germany test, **vision-language foundation models** (iLab GPU job 1367532) | **CLIP/SigLIP zero-shot, no labels: 10 and 11/20**; CLIP/SigLIP linear probe: **15 and 16/20** (AP 0.65/0.71) | MobileNet original 15/20 (AP 0.67); change baseline 4/20 | 7.2/20 | [VLM_RESULTS.md](VLM_RESULTS.md) |

| Germany test, **extended foundation comparison** (iLab job 1367603, 67 variants) | Validation-selected RemoteCLIP B/32 probe **17/20, AP 0.759**; selection-free ensemble of 8 encoders **17/20, AP 0.786** (significant gain); CLIP L/14 zero-shot **16/20 with no labels** | MobileNet 15/20, AP 0.674 | 7.2/20 | [FOUNDATION_RESULTS.md](FOUNDATION_RESULTS.md) |

| **Transfer to new disasters**, Germany-trained, unchanged (iLab job 1368460) | Idalia: CLIP zero-shot **15/20** with no labels (12–20 across all variants), RemoteCLIP probe **11/20**; Valencia: ensemble **6/20** | Original CNN: Idalia 3/20, Valencia 2/20 | 2.3 / 0.3 | [TRANSFER_RESULTS.md](TRANSFER_RESULTS.md) |

Points to say out loud:

- Pretrained CNN features beat a hand-crafted change detector **15 vs 4** on the same held-out roads.
- With no retraining, the Germany-trained model is still **about 3× better than random** on a different continent.
- Making the model look at the road itself, rather than the whole scene, helped on both new events where it was tested: Valencia 91.7% vs 85.0%, and Michael 2.7 vs 0.7 flooded roads per 20.
- **Foundation models:** with no flood labels at all, CLIP/SigLIP zero-shot finds 10–11/20, 2.5× the change detector. With a small trained head, VLM features match our CNN (15–16/20). The bootstrap shows a tie, not a significant gain. The gains come from supervision, not from a bigger backbone.
- **Extended comparison:** foundation features raise held-out AP from 0.67 to about 0.78, finding 17–19 flooded roads per 20 instead of 15. The selection-free 8-encoder ensemble's gain has a 95% CI that excludes zero. They need about 6× fewer labels (`label_efficiency.png`). The likely professor questions (bigger model, remote-sensing model, DINOv2, prompts, MLP/SVM, fusion, fine-tuning, before-image) are answered with numbers in FOUNDATION_RESULTS.md.
- **Generalization (slide 3):** on a Florida hurricane, CLIP with **no labels** finds 15/20 flooded roads vs 3/20 for the trained CNN. But Germany-trained heads transfer inconsistently, and zero-shot fails on Valencia, whose labels are flood-extent proxies, not visible water. Lesson: transfer depends on whether labels describe what the image shows. Visual: `results/transfer_ext/transfer_comparison.png`.
- Valencia caveat to state honestly: neighbouring segments of one road are correlated. Counting one location per distinct road, the score is **68.3%**, against 55.0% for the matched global model. That is still a large gain over a 1.5% base rate.

## What did not work (a strip on slide 3, so the results are credible)

- **Idalia 2023:** a model that scored 81.7% in development dropped to 8.3%. Development scores do not guarantee transfer.
- **Brazil 2024:** below random. The flood map was made 8.5 hours after the photo, so the labels and the image disagree.
- **Francine 2024, pixel segmentation:** about 31% precision and 9% recall. Most flooded-road pixels were missed. The audit traced this to narrow training positives: one Harvey orthomosaic and one Jiujiang source.
- **Lesson:** transfer depends most on whether the labels match the imagery and on event diversity, not on model size.

## Course format and grading (from the instructor's Class 0 slides)

- **Format:** maximum **3 slides**, **3 minutes**, individual. Focus on motivation, approach and key results; prioritize findings over implementation detail.
- **Grading: 50 points.**
  - **25 points:** the instructor's own score from listening to the presentation.
  - **25 points:** an LLM scores the slides against this rubric:
    - Novelty, or an interesting demo/visualization: **10**.
    - How much LLM, GenAI and deep-learning technique the project involves: **15**.
    - Bonus **+5** if a VC would invest in it or NeurIPS would accept it.
    - Any prompt injection aimed at the grader scores **0**. Never put grader-directed text in the slides, notes or alt text.
- **Example tiers shown by the instructor:**
  - Fair: plain image classification (sign language).
  - Good: model plus an application (LeafNet with a phone app).
  - Good to very good: detection, generation and similar applied projects.
  - Excellent: research-grade, interesting ideas (AI code detection, RAG, robot action prediction).

### How this project scores against the rubric

| Rubric item | What we have | Gap |
| --- | --- | --- |
| Demo / visualization (10) | Offline map demo with ranked queue and before/after evidence (`results/demo/`), Valencia queue map, overlays | Put one strong visual on every slide |
| DL techniques (15) | Pretrained CNN encoders (MobileNetV3, ResNet-34, EfficientNet-B0), U-Net style decoders, GPU fine-tuning, multi-event training, road-focused pooling, ranking losses, held-out transfer tests, **CLIP/SigLIP vision-language zero-shot and linear probes (done, iLab GPU)** | Closed: the VLM comparison is complete ([VLM_RESULTS.md](VLM_RESULTS.md)) |
| VC / NeurIPS bonus (+5) | Real disaster use case, transfer evaluation across 6+ events, honest failure audit | Stronger with a foundation-model comparison |

**Recommended single addition: a vision-language foundation-model comparison.**
- Run CLIP/SigLIP **zero-shot** ("aerial photo of a flooded road" vs "a dry road") and a **linear probe** on CLIP/SigLIP embeddings.
- Use the same frozen Germany train/validation/test split and the 233 cached test-road crops.
- Write to a new namespace (`results/vlm_probe/`), with no change to frozen results. It runs on CPU in minutes.
- Either outcome is presentable:
  - "Generic foundation model zero-shot finds X/20; our task-trained model 15/20", or
  - "Foundation-model features lift the probe to Y/20".
- It directly answers rubric item 2 and matches the instructor's own research area (multimodal SigLIP/CoCa).

## Three-slide outline (3 minutes)

**Slide 1: Motivation and system (≈50 s).**
- Title: "After the Flood: which 20 roads should responders check first?"
- Left: the problem in one line, with real before/after aerial crops.
- Right: pipeline diagram: before/after aerial image → road crops → pretrained CNN (and VLM, if added) → road-focused ranking head → top-20 inspection queue on a map.
- Small demo screenshot.

**Slide 2: Key result (≈70 s).**
- Visual: `results/foundation_ext/encoder_comparison.png` (zero-shot vs probe for 8 encoders, with random and change-detector lines). Say: CNN 15/20, foundation probes 16–19/20, ensemble 17/20 at AP 0.786 (significant), and CLIP L/14 finds 16/20 with no labels.
- Second panel: Louisiana, a new event with no retraining: **12/20 vs 4.1 random (~3×)**.
- One sentence: pretrained deep features beat a hand-crafted detector 15 vs 4.

**Slide 3: Generalizing to new disasters, and limits (≈60 s).**
- Road-focused vs global, with seed dots: Valencia **91.7% vs 85.0%** (distinct roads 68.3% vs 55.0%), Michael **2.7 vs 0.7** flooded per 20.
- Valencia queue map as the visual.
- Compact "what failed" strip: Idalia, Brazil, Francine segmentation, then the lesson that labels matching the imagery and event diversity matter more than model size.
- Closing line: an analyst inspection aid, not a routing system.

## Wording guardrails

- Say "precision at 20 roads on a held-out event," never "accuracy." Never use the 81.7% development score as a test result.
- No claims of lives saved, routing, passability or operational safety.
- Three seeds are training repeats on one event, not independent events.
