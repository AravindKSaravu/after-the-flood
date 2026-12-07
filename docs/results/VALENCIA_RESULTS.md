# Valencia independent event results

The expanded road-focused models found **[18, 18, 19] flooded segments in 20 checks**, averaging **91.7% precision**. Matched expanded global models found **[17, 18, 16]**, averaging **85.0%**. These are three training seeds on one frozen event, not three independent event tests.

The previous FloodNet-assisted checkpoints found **[10, 10, 9]**, averaging **48.3%**. Compare these held-out results with the earlier selected 80–85% Germany validation performance; validation precision is not an event-independent reliability guarantee.

## What was tested

The October 2024 flood in **Algemesí, Valencia, Spain**, using CEMS EMSR773 AOI04 and the same 31 October 10:22 UTC GeoEye-1 acquisition. No fitting, threshold tuning, checkpoint selection or new training used this event. All **22 saved post-event checkpoints** scored the same **3,966 segments**, including **61 current mapped flood exposures and 3,905 clear segments**.

The natural positive fraction is **1.54%**. Randomly checking 20 segments finds **0.31** positives on average. The achievable precision@20 ceiling is **100%**. This is a substantially more discriminating candidate set than Florence's 65 positives out of 66 candidates. The evaluations have different units and labels, so their raw scores should not be treated as directly comparable experiments.

These are fixed **100m road segments**, with tails shorter than 10m excluded. The 61 positives belong to **25 source OSM ways**; all candidates represent **1,096 source ways**. Adjacent segments are correlated. A separate sensitivity comparison checks only the first ranked segment from each source way and counts the label of that selected segment. It does not credit flooding elsewhere along the road.

## Comparison

Order within seed lists is 2026, 2027, 2028. All variants use MobileNetV3-Small; no ResNet or EfficientNet comparison has been performed. The original model is a frozen embedding plus logistic head. All values below are descriptive held-out results; no winner was selected for future training.

| Model family | Flooded / 20 by seed | Mean P@20 | Mean recall@20 | Mean AP | Flooded / 20, distinct source roads |
| --- | --- | ---: | ---: | ---: | --- |
| Original post-event | [2] | 10.0% | 3.3% | 0.040 | [2] |
| Germany fine-tune | [2, 3, 1] | 10.0% | 3.3% | 0.038 | [1, 2, 1] |
| Frozen encoder control | [2, 1, 1] | 6.7% | 2.2% | 0.042 | [1, 1, 1] |
| FloodNet + Germany | [10, 10, 9] | 48.3% | 15.8% | 0.272 | [5, 6, 5] |
| Earlier multi-event: road | [0, 11, 0] | 18.3% | 6.0% | 0.129 | [0, 5, 0] |
| Earlier multi-event: global | [0, 0, 0] | 0.0% | 0.0% | 0.029 | [0, 0, 0] |
| Expanded multi-event: road | [18, 18, 19] | 91.7% | 30.1% | 0.506 | [14, 13, 14] |
| Expanded multi-event: global | [17, 18, 16] | 85.0% | 27.9% | 0.465 | [10, 11, 12] |

![Comparison](../../results/valencia/comparison.png)

The primary metric answers: **if an analyst can verify only 20 local road segments, how many mapped flooded segments does the queue identify?** Recall reports the share of all mapped positives found within that budget; AP measures the full ranking. Training loss is not a held-out success metric. Overall accuracy would be misleading here: predicting every segment clear would score 98.46% accuracy while identifying no flooding. Raw model scores are not calibrated probabilities. The remaining positives after the budget are uninspected positives, not threshold-classifier false negatives.

## Saved image evidence

Qualitative examples use seed 2026 for both expanded variants; all seed results remain in the table. This is post-hoc error analysis, not model selection. Cases follow rank rules on distinct source ways: first road-only hits, first original-only hits, first road-model false alarms, and lowest-ranked positives. Review full-unit crop sequences rather than assuming the middle crop represents the target. The label describes mapped exposure somewhere on a segment; individual crops may show a dry portion.

![Candidate roads and first 20 checks](../../results/valencia/queue_map.png)

- [road_only_hit: osm/409810267:15](../../results/valencia/review/road_only_hit_409810267_15.jpg) — target 1; mapped wet length 56.1m; original/expanded-road/expanded-global ranks 438/1/1.
- [road_only_hit: osm/234563929:30](../../results/valencia/review/road_only_hit_234563929_30.jpg) — target 1; mapped wet length 82.1m; original/expanded-road/expanded-global ranks 23/3/2.
- [focused_only_vs_global: osm/326328778:0](../../results/valencia/review/focused_only_vs_global_326328778_0.jpg) — target 1; mapped wet length 81.7m; original/expanded-road/expanded-global ranks 2611/12/26.
- [focused_only_vs_global: osm/234774663:13](../../results/valencia/review/focused_only_vs_global_234774663_13.jpg) — target 1; mapped wet length 100.0m; original/expanded-road/expanded-global ranks 3879/13/46.
- [global_only_vs_focused: osm/235134732:1](../../results/valencia/review/global_only_vs_focused_235134732_1.jpg) — target 1; mapped wet length 25.5m; original/expanded-road/expanded-global ranks 1069/23/19.
- [original_only_hit: osm/822679848:0](../../results/valencia/review/original_only_hit_822679848_0.jpg) — target 1; mapped wet length 38.7m; original/expanded-road/expanded-global ranks 10/286/294.
- [road_false_alarm: osm/1068865084:0](../../results/valencia/review/road_false_alarm_1068865084_0.jpg) — target 0; mapped wet length 0.0m; original/expanded-road/expanded-global ranks 12/14/9.
- [road_false_alarm: osm/83607074:2](../../results/valencia/review/road_false_alarm_83607074_2.jpg) — target 0; mapped wet length 0.0m; original/expanded-road/expanded-global ranks 3159/20/542.
- [road_low_ranked_positive: osm/409810257:7](../../results/valencia/review/road_low_ranked_positive_409810257_7.jpg) — target 1; mapped wet length 16.4m; original/expanded-road/expanded-global ranks 2693/3660/2710.
- [road_low_ranked_positive: osm/152975823:31](../../results/valencia/review/road_low_ranked_positive_152975823_31.jpg) — target 1; mapped wet length 14.5m; original/expanded-road/expanded-global ranks 3803/3482/3339.

Visual interpretations are hypotheses. The blue flood-map row is for post-hoc review only and never enters model inputs. Extent labels are not independent direct road passability observations. Preserve apparent disagreements; do not relabel the test after viewing model errors.

## Limits and next research step

Read the [crop-by-crop interpretation](../../results/valencia/review/README.md). It distinguishes gains shared by both expanded variants, additional hits from road focus, complementary old-model hits, false alarms, diluted localized flooding, and apparent disagreements between visible pavement and the extent-derived target. These observations do not change any labels or predictions.

This is an **extent-derived inundation exposure** test. Clear means no mapped current flood or flood trace within the analysed footprint, not independently verified drivable pavement. CEMS metadata lists 2m imagery used in delineation. Maxar pansharpened visual pixels are delivered on a 0.305m grid, but native GSD is about 0.75–0.76m and off-nadir viewing is about 42 degrees. Boundary errors, untagged elevated roads, clouds, and image/vector registration remain possible. Tagged bridges/tunnels and explicit not-analysed areas were excluded before scoring. No flood labels enter geometry masks.

Keep Valencia outside all future fitting and selection. The next useful development work is geographically varied, directly checked local road labels with difficult clear examples near water, plus label/alignment audits. Select models using multiple development events and then evaluate on another untouched event. A larger backbone alone cannot resolve uncertain targets or geographic shift. More compute is useful only when testing a predefined training comparison.

## Preservation and reproducibility

All **4,008 previous result-file hashes and all 22 checkpoint hashes** matched their frozen references. The prior Florence audit also independently passed without changing any files. Every new full ranking, top-20 export, distinct-source-road shortlist, candidate ID/label, rank order and AP was independently audited. Training/validation event and ID separation was checked. CPU inference used PyTorch 2.10.0+cpu.

Read [protocol](../../results/valencia/protocol.json), [pre-inference supplement](../../results/valencia/supplement.json), [input QA](../../results/valencia/input_qa.jpg), [metrics](../../results/valencia/metrics.json), [verification](../../results/valencia/verification.json), [image cases](../../results/valencia/review/cases.json), and [image source URLs and hashes](../../results/valencia/image_assets.json). Local RGB/mask inputs are stored losslessly in `work/valencia/inputs.zip`; raw vector/road/source snapshots are preserved in `data/valencia/` and kept outside Git. Published outputs and their freeze manifest are under `results/valencia/`. `valencia_test.py audit` is read-only after completion; do not rerun completed evaluations.

Sources: [European Union Copernicus EMS](https://mapping.emergency.copernicus.eu/activations/EMSR773/), [Maxar Open Data, CC-BY-NC-4.0](https://maxar-opendata.s3.amazonaws.com/events/Floods-Spain-Oct24/collection.json), [OpenStreetMap contributors, ODbL](https://www.openstreetmap.org/copyright). Source screening and unit-selection limitations are documented in [the plan](../protocols/VALENCIA_TEST_PLAN.md).
