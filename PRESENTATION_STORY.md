# Presentation story: what to present and why it is enough

Decided **21 November 2026**. Goal: a final deep-learning course project presentation at the standard set by the class's Nov-20 decks, not an operational system.

## Verdict: present what we have; stop searching for new data

The class decks reviewed (Nov-20 day-1 folder) are typically 1–4 slides. Each has one problem, one model, and a headline number against a baseline, often on synthetic or single-source data. This project already exceeds that bar:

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

Points to say out loud:

- Pretrained CNN features beat a hand-crafted change detector **15 vs 4** on the same held-out roads.
- With no retraining, the Germany-trained model is still **about 3× better than random** on a different continent.
- Making the model look at the road itself, rather than the whole scene, helped on both new events where it was tested: Valencia 91.7% vs 85.0%, and Michael 2.7 vs 0.7 flooded roads per 20.
- Valencia caveat to state honestly: neighbouring segments of one road are correlated. Counting one location per distinct road, the score is **68.3%**, against 55.0% for the matched global model. That is still a large gain over a 1.5% base rate.

## What did not work (one slide, so the results are credible)

- **Idalia 2023:** a model that scored 81.7% in development dropped to 8.3%. Development scores do not guarantee transfer.
- **Brazil 2024:** below random. The flood map was made 8.5 hours after the photo, so the labels and the image disagree.
- **Francine 2024, pixel segmentation:** about 31% precision and 9% recall. Most flooded-road pixels were missed. The audit traced this to narrow training positives: one Harvey orthomosaic and one Jiujiang source.
- **Lesson:** transfer depends most on whether the labels match the imagery and on event diversity, not on model size.

## Suggested slide outline (3–4 slides, matching the class format)

1. **Problem and system.** "After a flood, which 20 roads should an analyst check first?" Pipeline: before/after aerial image → road crops → ImageNet MobileNetV3 features → road-focused ranking head → top-20 queue on a map. Show one demo screenshot from `results/demo/index.html`.
2. **Main result.** Germany held-out bar chart: change baseline, random, our model. Add the Louisiana external bar ("no retraining, ~3× random").
3. **Scaling to new disasters.** Road-focused vs global on Valencia and Michael, with seed dots. Use `results/valencia/queue_map.png` or `comparison.png` as the visual.
4. **Limits and lessons.** Idalia, Brazil and Francine in one compact table, plus "inspection aid, not a rescue-routing or passability system."

Available figures: `results/valencia/comparison.png`, `results/valencia/queue_map.png`, the `results/overlays/` and `results/evidence/` image examples, `results/demo/` and the `results/francine_audit/` figures.

## Wording guardrails

- Say "precision at 20 roads on a held-out event," never "accuracy." Never use the 81.7% development score as a test result.
- No claims of lives saved, routing, passability or operational safety.
- Three seeds are training repeats on one event, not independent events.
