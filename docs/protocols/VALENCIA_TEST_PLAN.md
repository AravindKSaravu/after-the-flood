# Valencia: a new independent event test

Compare all 22 saved post-event checkpoints on the October 2024 Valencia flood. No training, checkpoint selection, threshold fitting, or changes to prior evaluations are permitted. The protocol was locked before any model scored the new inputs.

## Area and sources

- Complete Copernicus EMSR773 AOI04, Algemesí, intersected with publicly available same-pass GeoEye-1 imagery and the CEMS analysed footprint. Image acquisition is 31 October 2024 around 10:22 UTC; flood labels use that acquisition. Source IDs, geometry, imagery bytes, model weights, and historical outputs are fingerprinted in [the protocol](../../results/valencia/protocol.json).
- [Copernicus EMS](https://mapping.emergency.copernicus.eu/activations/EMSR773/) provides interpreted flooded-area polygons, separate flood traces, and 75 explicit not-analysed polygons. These support **extent-derived inundation exposure**, not verified road passability, water depth, or emergency routing.
- [Maxar Open Data](https://maxar-opendata.s3.amazonaws.com/events/Floods-Spain-Oct24/collection.json), GeoEye-1 catalog `1050050090DE8700`, provides pansharpened RGB. The distributed grid is 0.305m; the recorded native GSD is approximately 0.75–0.76m. Upsampling does not add native detail. Copyright Maxar, CC-BY-NC-4.0, used for noncommercial educational research.
- Historical [OpenStreetMap](https://www.openstreetmap.org/copyright) motor-road ways as of **28 October 2024**, before the event, supply a complete candidate network. OSM contributors, ODbL. Crisis-only affected-road layers were rejected as a source of the complete network.

## Fixed units and labels

Divide each source way into 100m intervals **before** intersecting flood or observation geometry; discard tails shorter than 10m. These are actionable road segments, not independent events or necessarily distinct named roads. Their unit differs from previous whole-source-road evaluations, so raw counts across datasets are not directly comparable.

Retain segments with at least 95% observed length. Positive targets require at least 5m and 10% of the segment inside current mapped flooding. Clear targets require zero flood and zero flood-trace overlap. Nonzero overlaps below the positive criteria are ambiguous and excluded. All tagged bridges and tunnels are excluded without consulting labels. Collapse near-duplicate physical lines within 3m with at least 80% shorter-line overlap and directions within 20 degrees; conflicting label groups are excluded.

Before crop eligibility, there are **3,967 segments: 61 positive and 3,906 clear**. No class balancing or selection using predictions is applied. Crop checks must retain at least 40 positive and 100 clear segments, or the evaluation stops before inference.

## Inputs and ranking

Use the existing 128×128 RGB input, 0.3m grid, 25m sampling step and 4m geometry-only road mask. CEMS unobserved areas and missing image pixels are neutralised to RGB128; eligible crops require at least 85% valid pixels. Input masks contain no flood polygons. Tile overlap is resolved by fixed filename order, with no fitted image alignment.

Aggregate crop logits by their mean for each road segment. The original logistic model uses its existing mean-embedding aggregation and saved preprocessing/head. All models score identical eligible segments. Ties sort by source segment ID.

The primary outcome is flooded segments found within **20 checks**, reported as precision@20. Also report recall@20, AP, natural prevalence, random-shortlist expectation, and the number of distinct source ways represented in the first 20 checks. Three training seeds reuse one event and are not geographic replication. No winner is selected for future fitting using these test results.

## Source screening before inference

Dorian was rejected because NOAA's Bahamas images were much later than the flood mapping. Initial Brazil grading road layers were affected-only and did not supply an unbiased complete network. Same-day high-resolution Spain sources were investigated next. The public Horta Sud image intersection had too few positive source ways. Algemesí was screened for label feasibility, and fixed 100m units were chosen to avoid arbitrary long OSM-way lengths diluting local road flooding. All source and unit decisions preceded checkpoint inference; this is a feasibility-selected event, not a randomly sampled disaster.

## Verification and preservation

`valencia_test.py freeze` recorded hashes of all **4,008 existing result files** and all **22 checkpoint files**. `prepare` creates a separately locked input manifest, crop hashes and QA panel. `evaluate` refuses an existing predictions directory, loads frozen weights, and performs CPU inference only. `audit` independently checks every candidate ID/label, rank, sort order, top-20 count and AP, and rechecks all protected bytes. `lock` freezes the completed new outputs. Completed evaluations must never be rerun or changed.

No claims of 80–85% precision, a superior model, reliable passability, or broad generalization are justified in advance. Geographic, sensor, label-boundary, road-unit, off-nadir, and neighboring-segment correlations must accompany interpretation.

## Completed comparison

The crop checks retained3,966 segments,61 positive and 3,905 clear, from 1,096 source ways. Positives belong to 25 ways. Expanded focused seeds found18/18/19 in 20 (91.7% mean), expanded global17/18/16 (85.0%), FloodNet10/10/9 (48.3%). The pre-inference supplement restricts a second queue to one checked segment per source way:14/13/14,10/11/12,and 5/6/5 respectively. All 22 rankings passed independent ID/label/count/sort/AP audits and all 4,008 historical hashes matched. See [the final report](../results/VALENCIA_RESULTS.md). Keep this event outside future fitting and model selection.
