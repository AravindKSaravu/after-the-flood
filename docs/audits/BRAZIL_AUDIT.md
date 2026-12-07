# Brazil imagery, road alignment and flood-label audit

The audit found **a mismatch between visible road conditions and the mapped exposure targets, plus real model false alarms**. It found no evidence of corrupted exported inputs or a uniform coordinate-system mistake. Local road correspondence is uncertain in several narrow, obscured corridors. These findings explain why the Brazil score is hard to interpret as road-flood detection accuracy; they do not establish what fraction of the collapse comes from labels, imagery, alignment or the model.

The existing result remains **6.7% mean distinct-road precision** for the validation-selected family, versus 5.0% for the previous expanded road model and 10.8% for the fixed random-queue reference. No labels, predictions, checkpoints or evaluations were changed, and no model was fitted or rescored.

## Checks that passed

| Check | Finding |
| --- | --- |
| Original imagery and geographic source hashes | Matched frozen references, including both TIFFs |
| Candidate and label reconstruction | All 2,747 rows exactly reproduced after normalizing JSON geometry representation |
| Top-20 exported inputs | All 70 RGB crops and binary road masks reconstructed pixel-for-pixel from original TIFFs and frozen transforms |
| Coordinate reference system | Both TIFFs and road calculations use UTM 22 south, EPSG:32722 |
| Preservation | All 4,332 pre-existing result files, nine new checkpoints, and 22 previous checkpoints remain unchanged |
| Diagnostic spatial-index calculation | Checked against direct geometric intersections on 12 shifts |

The reconstruction proves that the published examples correspond to the specified sources and transforms. It does not prove that OSM, satellite geolocation or hydraulic flood boundaries align perfectly with physical roads. Gray in a wide context image denotes unavailable context imagery; it does not automatically mean the model received an invalid crop. The minimum saved model-crop observed fraction is recorded in the additional checks.

## 1. The flood map and RGB image describe different evidence and times

The WorldView-3 imagery was acquired **8 May 2024 at 13:24:13 UTC**. The frozen CEMS temporal extent is timestamped **22:00 UTC**, approximately **8 hours 36 minutes later**. The official CEMS report describes hydraulic reconstruction for temporal flood analysis, while its separate delineation product uses optical/SAR observations. The project used the temporal-analysis extent, not direct road-surface annotations. See the [official CEMS report](https://riskandrecovery.emergency.copernicus.eu/EMSN194/reporting/), its [StoryMap](https://arcgis-maps.jrc.ec.europa.eu/portal/apps/storymaps/stories/3b79b96ad67a4e0ba784ffef6a00c0d7), and [Maxar acquisition metadata](https://maxar-opendata.s3.amazonaws.com/events/Brazil-Flooding-May24/ard/acquisition_collections/1040010096551700_collection.json). Retrieved source JSON and URLs are saved in results/brazil_audit/sources.

Consequently, a later modelled exposure positive may show exposed pavement in the earlier RGB. This is an image/target disagreement; the audit cannot determine whether it reflects temporal change, model-boundary error, elevation/protection effects, or another source limitation. It is not sufficient evidence to replace the official map with a new visual label.

**Example: Estrada das 3 Meninas, OSM:470020261, unit 5.** The full 100 m unit lies inside the eroded positive interior, but the earlier image clearly shows exposed pavement and white junction markings. The road line follows the carriageway. Its frozen full-location rank is 2,459/2,747. Calling that low score a definite visible-flood miss would overstate what the imagery supports.

![Mapped-positive road with visible pavement and markings](../../results/brazil_audit/case_13.jpg)

**Further examples:** case 11 shows exposed pavement/vehicles on a mapped-positive street, case 25 is a fully interior positive with visible pavement and vehicles, and case 26 is a marked road connector under later mapped exposure. The only mapped hit in the representative top 20, case 22, is a dark private service corridor whose visible water status remains uncertain. A mapped hit is not independently verified inundation.

## 2. The model ranks dark urban corridors ahead of clearer flood evidence

**Example: OSM:938804307, rank 1.** This mapped-negative location is a narrow dark corridor between red-roof buildings, with no obvious on-road floodwater. The same pattern occurs among the next leading false alarms. Shadows, roofs and urban texture are plausible confounders; no feature attribution or causal intervention was performed, so this is a hypothesis rather than proof of what the network used.

![Highest-ranked mapped false alarm](../../results/brazil_audit/case_17.jpg)

**Example: Avenida Guaiba, OSM:38224911, unit 4.** Muddy inundation is plainly visible along and adjacent to the shoreline corridor, with parts hidden by trees. This location ranks 29, outside the inspection queue. The adjacent unit ranks 34. They are two locations on the same source road, not independent road failures. Precise pavement coverage remains partly obscured, but this is substantially stronger visible flood-scene evidence than the leading dark-street examples.

![Visible muddy flood scene missed by the first twenty checks](../../results/brazil_audit/case_23.jpg)

The frozen representative ranking has ROC AUC **0.485**, approximately chance discrimination against the fixed proxy targets. This post-hoc diagnostic uses saved scores only; it is not a new benchmark or grounds to reverse the ranking. The collapse is not merely an unlucky choice of twenty relative to an otherwise strong ranking.

## 3. Road focus still admits substantial non-road context

The exact network concatenates a whole-crop feature average with two road-weighted feature vectors. Road masks therefore do not remove surrounding imagery. On a 128-pixel input spanning 38.4 m, the intermediate feature grid is 8×8 and the final grid is 4×4, corresponding to 4.8 m and 9.6 m cell spacing. Convolutional receptive fields extend farther than individual cells. Narrow lanes can share features with roofs and trees even when the source line is correctly positioned.

Top-two pooling selects the strongest two crop logits, not necessarily the crops containing physical water. It can retain a strong false urban cue. The audit did not fit a replacement pooling method or choose a new family using Brazil.

## 4. Local alignment deserves review; a small global shift is not an adequate explanation

Several samples follow visible roads well, including cases 3, 5, 7, 8, 11 and 13. Others cross densely roofed or obscured corridors: cases 2, 10, 14 and 15 warrant local road-identity/alignment review. In particular, case 10's line crosses a roof/lane corridor where correspondence with the visible street is uncertain. Independent ground control is needed to distinguish a source-road problem from obscured or narrow access roads. Case 15 is explicitly an alley, and case 26 is a short connector; their appearance alone does not establish incorrect geometry.

A fixed diagnostic moved each source line by +5 m and −5 m east and north, applying the original rules solely to measure sensitivity. **83/2,747 locations (3.0%)** changed label or eligibility under at least one shift. This is simulated sensitivity, not a measured registration error, corrected evaluation, or estimate of mislabeled roads. It does not rule out larger local problems or temporal/map uncertainty, but does not support a small uniform shift as the sole explanation.

## 5. Partial-road targets contribute uncertainty but do not explain everything

Of 296 positive locations, 126 have less than half their length in the eroded positive extent; 74 have at least 90%. Their median frozen ranks are approximately **1,470** and **1,460**, respectively. Strong-overlap positives are also ranked poorly, and some visibly disagree with the earlier image. Partial-road pooling dilution alone therefore does not explain this result.

## Review scope and limitations

The 26 context panels include eight positives and eight negatives selected by a fixed SHA-256 ordering, the first five false alarms in the predesignated seed-2026 queue, its mapped hit, and four extreme-ranked positive locations. This is a small diagnostic sample. Review judgements are AI-assisted visual inspections, not independent human ground truth, and do not establish a population label-error rate. Cyan boxes show the actual model-input footprints; yellow shows the frozen road line; blue shows the later CEMS extent. Wider contexts are diagnostic views, not new model inputs. The [case index](../../results/brazil_audit/README.md) and [explicit observations](../../results/brazil_audit/visual_review.json) include all 26 cases and uncertain findings.

## Recommended next experiment

First obtain acquisition-matched, independently reviewed local road labels on new development imagery. Include visibility/occlusion flags, road-identity checks, dark streets and roofs as negatives, and examples where water is adjacent to a dry road. Check geometry against visible pavement before adopting labels. Use at least two independent reviewers or an adjudication process for uncertain cases.

Then compare a model with explicit local road supervision and less whole-scene dependence against the current architecture on event-separated development sets. Reserve a fresh event before fitting. A larger encoder or additional epochs alone does not address the demonstrated target mismatch or establish improved geographic transfer.

Brazil remains frozen as a documented model-assisted exposure test. Any later directly reviewed label study must be reported separately and cannot be called an untouched re-test. All earlier evaluations remain frozen as well.

Reproduce with `audit_brazil.py` and verify preservation with `verify_brazil_audit.py`. Machine-readable findings are in results/brazil_audit/analysis.json and additional_checks.json. No corrected accuracy claim is produced by this audit.
