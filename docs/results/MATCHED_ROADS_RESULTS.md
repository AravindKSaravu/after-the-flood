# Acquisition-matched road-pixel test

Validation selected **tuned** before the new Hurricane Francine 2024 event was loaded.

The run completed, downloaded and passed independent native-count auditing on all 3,750 images. All 4,400 previous result/checkpoint files remain unchanged.

| Three-seed mean on Francine | Precision | Recall | Flooded-road IoU | F0.5 |
| --- | ---: | ---: | ---: | ---: |
| Frozen encoder |24.5%|10.7%|7.8%|18.9%|
| Fine-tuned encoder |30.8%|9.3%|7.5%|20.2%|

Fine-tuning improved precision by 6.3 percentage points, but missed 90.7% of annotated flooded-road pixels on average. Recall and IoU did not improve. These results do not establish reliable operational flooded-road detection. These are three seeds on one event, not independent geographic replications. See the [comparison, saved examples and next steps](../../results/matched_roads/review/README.md).

Metrics describe flooded versus clear pixels **conditional on publisher-labelled roads**. They do not measure automatic road extraction, twenty distinct physical roads, or verified passability.

| Model | Precision | Recall | Flooded-road IoU | F0.5 | Fixed threshold |
| --- | ---: | ---: | ---: | ---: | ---: |
| frozen_2026 | 21.1% | 14.2% | 9.3% | 19.2% | 0.85 |
| tuned_2026 | 34.6% | 7.0% | 6.2% | 19.4% | 0.80 |
| frozen_2027 | 29.0% | 7.8% | 6.6% | 18.8% | 0.85 |
| tuned_2027 | 30.7% | 7.3% | 6.3% | 18.7% | 0.85 |
| frozen_2028 | 23.6% | 10.1% | 7.6% | 18.6% | 0.85 |
| tuned_2028 | 27.2% | 13.5% | 9.9% | 22.6% | 0.85 |

All earlier evaluations and the new Francine evaluation are frozen. This is one aerial event, not proof of satellite deployment reliability. The old road-shortlist precision numbers have different units and are not directly comparable.

Raw integer confusion counts, per-image predictions, publisher labels and independent verification are in results/matched_roads/heldout. See MATCHED_ROADS_PLAN.md for source provenance and limitations.
