# Expanded events and validation

Status: CPU job1358081 and GPU job1358082 completed successfully, with downloads and audits finished. See [EVENT_EXPANSION_RESULTS.md](../results/EVENT_EXPANSION_RESULTS.md). All22 models found20/20, but65 of66 test candidates were positive, so this highly enriched test cannot identify a best model. All previous evaluations and the new Florence outputs remain frozen.

This experiment addresses the last study's weakest constraint: checkpoint selection had only five flooded validation roads. It preserves every published evaluation and adds independent training and test events. I chose reviewed extent-derived road labels for the new event test.

## Frozen event roles

| Role | Events and sources | Rules |
| --- | --- | --- |
| Training | Germany 2021 west; Harvey 2017; Matthew 2016 | Original Germany training roads and Harvey road annotations; all nine Matthew study sites with derived exposure labels |
| Validation | Ian 2022 and Laura 2020 | All 25 published Ian road scenes plus both Laura scenes; spatial redundancy/conflicting labels audited; each event equally weighted |
| New test | Florence 2018 | All three study sites, one shared 20-check budget; no target arrays processed until all six checkpoints are frozen |
| Protected | Original Germany evaluations, Louisiana East, all Idalia and Michael imagery | No fitting, selection or regenerated predictions on these test areas |

Laura was training data for the old models. It is excluded from all new training and used for validation here. Every new run starts from ImageNet, so it does not inherit an old Laura-trained checkpoint. The old models are compared only on the new Florence event. No old validation or test predictions are rewritten.

The Ian annotation audit found 240 positive source-road lines before coverage checks and deduplication, versus five previously. Laura previously supplied 28 eligible positive roads. These counts describe source annotations, not independent flood events or a guaranteed final validation count. The data job must retain at least 50 positive validation roads overall and at least ten per validation event after eligibility and deduplication. Otherwise it stops before training.

## New source and label standard

[Inundation2Depth, DOI 10.5281/zenodo.17308287](https://zenodo.org/records/17308287), from the Geospatial and Remote Sensing Lab at North Carolina A&T State University, supplies post-event RGB and reviewed inundation extent for nine Matthew and three Florence sites. The [data paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12765332/) describes model-assisted extent mapping followed by visual corrections. Its depth products are not model inputs or targets in this experiment. Dataset imagery and maps remain outside Git and are attributed to their authors.

Known road geometry comes from [U.S. Census TIGER/Line 2016](https://www.census.gov/geographies/mapping-files/time-series/geo/tiger-line-file.2016.html), a snapshot before both new events. Eight county archives were downloaded and SHA-256 pinned. Only primary, secondary, and local road classes S1100/S1200/S1400 are admitted. The local parser verified 34,912 such source lines across these counties; only lines inside a study footprint become candidates.

The new target is **mapped road-inundation exposure**. It is not direct human inspection of flooded roads, water depth, physical road closure, or vehicle passability. A bridge can intersect mapped water below it; image timing, extent boundaries, road-map error, and spatial resolution can affect labels. This result must be reported separately from the earlier direct road-annotation tests.

On each clipped road fragment of at least ten meters, a positive requires at least five meters and ten percent of the line to overlap mapped inundation. A negative requires zero overlap. Smaller nonzero overlaps are ambiguous and excluded. At least 95% of the line must have valid extent coverage. These conservative rules were fixed before reading Florence targets or model scores. Every model receives the same admitted test candidates and crops.

CRASAR retains its original any-flood source-road labels. Training uses localized crop targets; the new extent-derived crop positive requires three meters of mapped overlap, and ambiguous training crops are skipped. Test crop selection uses geometry and image validity only, never local flood labels. Road masks always come from geometry with a four-meter buffer and never contain extent or damage labels. All imagery is evaluated at the same 128-pixel, 0.3-meter input grid; the new source is coarser imagery resampled to that grid.

## Training and comparison

Train three road-focused seeds and three matched global controls: 2026, 2027, and 2028. Architecture, trainable blocks, frozen BatchNorm, optimizer, augmentation, and maximum 20 epochs/patience five remain as in the completed study. Both variants have equal parameter counts; the control supplies all-ones masks. Sampling balances training event and road class.

Selection averages full-event AP equally over Ian and Laura, with mean event hits at 20 as tie-breaker. This includes negative-only scenes in each event's ranking rather than dropping them from the event metric. The legacy history key `mean_scene_ap` stores this mean-event quantity for this version; per-group values identify the events. All six selected checkpoint hashes must be written before Florence label processing.

Six new checkpoints and all 16 existing post-event checkpoints will rank the same Florence roads. Report each seed, precision/recall at 20, AP, the random-prevalence baseline, and achievable precision ceiling. Repeats on one event are not independent event replications; do not select a winner using Florence scores or pool derived-label results with prior gold-standard road results.

## Data integrity and geographic separation

The protocol pins CRASAR revision `5b7d32ca39ec441edcf79390c04ff61a34763417` and the 13,125,756,399-byte Raw Data archive with published MD5 `314b586c1d29067c8b5f539560cb3288`. The source contains nested Full Scenes and Tiles ZIPs. The job verifies the full outer digest, nested ZIP CRCs, selected input hashes, and derived crop hashes. It discovers all 12 image/extent pairs before training and stops on missing or ambiguous layouts. The publisher filename `Chinquaqin` is explicitly aliased to Chinquapin; the selected file inventory is recorded.

Validation near-parallel lines are grouped when at least 80% of the shorter line lies within three meters of another and their endpoint directions differ by at most 20 degrees. A consistent group retains the longest line, with stable-ID tie-breaks. Groups with conflicting targets are excluded. This limits repeated views of the same road and records every collapsed/excluded group; remaining neighboring road segments are still correlated.

Read-only reuse of old training crops is checked against 15,232 pinned image/mask hashes and original manifest hashes. Only the allowed roles enter the new manifests. Model/data manifests, event IDs, candidate IDs, and protected-area boundaries are audited. Matthew and Florence site footprints are checked for geographic overlap from RGB headers before fitting; this does not open Florence extent arrays. The complete new manifests and post-filter class counts are mandatory checks before training.

All **3,948 historical result files** and all 16 old checkpoint hashes were verified locally. The separate namespace is `results/event_expansion/` and `work/event_expansion/`. Old predictions and checkpoint bytes remain unchanged. Local regression checks exercised georeferenced extent targets, ambiguous/unknown exclusion, geometry-mask independence from labels, spatial conflict handling, event-balanced selection, and model gradient flow. The original Michael evaluation also passed a read-only verification after the shared code changes.

## Rutgers execution

The launcher submits two jobs with one login:

1. CPU-only data preparation, 24 GB RAM, maximum 12 hours. It prepares training/validation and verifies the declared label counts, geography, source schema, and inputs. It downloads about 88 GB of Ian imagery one scene at a time and the 13.1 GB new archive; existing eligible data is reused by hash.
2. A dependent GPU job, one GPU, 24 GB RAM, maximum ten hours. It starts only after data success, trains six runs, freezes checkpoints, prepares Florence targets, and scores the held-out event. If data preparation fails, the helper cancels only this pending dependent job.

Large rasters and ZIPs use the `/common/users` project volume. The runtime checks both filesystem space and per-user quota and requires 32 GiB headroom. Only the small temporary environment uses `/tmp`; the verified inheritance/Pillow/CUDA fixes are retained. Pip caching is disabled. Successful scene preprocessing removes its own raw raster; historical data and checkpoints are preserved. CPU data preflight does not require CUDA; the training job must pass a CUDA/model/checkpoint preflight.

```powershell
& "C:/Users/aravi/OneDrive/Documents/Computer Science/Deep Learning/FP/.venv/Scripts/python.exe" "C:/Users/aravi/OneDrive/Documents/Computer Science/Deep Learning/FP/rutgers_expansion.py"
```

Keep the window open. It reports both job IDs, streams both real Slurm logs, downloads the models/results, and runs the local audit. On a monitoring disconnect, resume the existing jobs without submitting again:

```powershell
.\.venv\Scripts\python rutgers_expansion.py --resume DATA_JOB GPU_JOB
```

After successful download, `EVENT_EXPANSION_RESULTS.md` will contain actual results. The current code/schema verification does not establish source-label accuracy or promise model improvement. If an input schema or data quality check fails, report it before proceeding rather than changing a test event based on outcomes.

[Protocol](../../results/event_expansion/protocol.json) · [Source checksums and implementation rules](../../results/event_expansion/supplement.json) · [Ian inventory](../../results/event_expansion/ian_inventory.json) · [Local verification](../../results/event_expansion/implementation_verification.json)
