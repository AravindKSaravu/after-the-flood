# After the Flood

## Active experiment: precision for twenty distinct roads

- User authorized Rutgers training/validation for distinct-road precision and one new untouched event test. Registered results/distinct_roads/protocol.json; all 4,105 existing result-file hashes and all 22 checkpoints are protected. Do not modify or fit on previous test events, including Valencia. Ida was investigated then explicitly rejected because SpaceNet Louisiana already tests that event; no Ida data enter the new study.
- Nine matched warm-started RoadFocused/MobileNetV3-Small runs: mean bag BCE control, top-two-crop bag BCE, and top-two pooling plus same-event hard-negative ranking loss; three seeds each. Parent-balanced batches, known localized crop supervision, and checkpoint/family selection by macro event precision@20 for distinct source roads. Selection counts the selected location's label, never another flooded part of that road. No test winner selection.
- Permitted training: Germany west385 rows/225 source roads; Harvey437/148; Matthew1126/1119. Validation: Ian8355/2441 and Laura487/48. Crops:26,519train and16,445validation. Laura has12 positive source roads, so its P20 ceiling is60% and macro validation ceiling80%. Development parent IDs use a pinned retrieval-time map reference only to group fixed publisher candidates; changed segmentation/exclusions are disclosed in DISTINCT_ROADS_PLAN.md.
- New event: Rio Grande do Sul, Brazil, May2024, southern Porto Alegre footprint. Two cloud-free WorldView3 tiles from8May13:24UTC and CEMS EMSN194 P06 model-assisted extent from8May22:00UTC; timing difference8h36m. OSM road IDs/date25April2024. Fixed100m units, positive5m-eroded interior and clear5m-buffer exclusion, bridge/tunnel/ambiguity/duplicate exclusions. Frozen metadata:2747 locations,296 positive,1471 source roads,210 positive source roads. This is conservative extent-derived exposure, not verified pavement/passability truth. Source bytes and candidate IDs/targets are frozen before fitting.
- New isolated modules are distinct_*.py, rutgers_distinct.py and analyze_distinct.py; legacy model/data code is copied under work/distinct_roads/legacy rather than changing files required by old audits. Three dependent Slurm jobs perform CPU development verification -> GPU nine runs -> CPU test/comparison. Cache verified development pixels once on GPU across all runs. Test preparation is blocked until nine checkpoint hashes and the validation-only family recommendation exist.
- CPU checks passed all three complete training/checkpoint paths on disjoint source parents from Germany's original TRAIN partition, gradient and BatchNorm freezing, reload equality, localized pooling/padding/ranking, distinct-location label semantics, parent matching and Bash syntax. Package is ready at work/distinct_roads/distinct-upload.tar.gz (~89MB). Existing result hashes still match. Current state: PREPARED AND LOCALLY VERIFIED; NO EXPERIMENT GPU TRAINING OR BRAZIL INFERENCE YET. Rutgers BatchMode SSH was denied; an interactive hidden password prompt is required. Launch rutgers_distinct.py, record all three job IDs, and resume with --resume DATA TRAIN TEST if monitoring disconnects. After completion, independently audit downloaded results and freeze the new event. Do not claim precision improved until observed results establish it.

## Latest milestone: independent Valencia comparison

- Selected EMSR773 AOI04 Algemesí, Spain, after label-only feasibility checks. GeoEye-1 RGB and CEMS polygons use the 31 October 2024 acquisition around 10:22 UTC. OSM road geometry predates the flood (28 October). See VALENCIA_TEST_PLAN.md.
- Cut 100 m road units before flood intersections. Require 95% observed length; positives need at least 5 m and 10% current-flood overlap; clear targets have zero flood/trace overlap. Exclude ambiguous targets, tagged bridges/tunnels and duplicate physical lines. Units differ from earlier whole-source-road tests and neighboring units are correlated. Targets describe mapped exposure, not passability truth.
- The protocol froze all 4,008 prior result-file hashes, all 22 checkpoints, source bytes, candidates and rules before inference. No fitting or selection uses Valencia. Native RGB GSD is approximately 0.75–0.76 m, delivered on a 0.305 m grid and resampled to the existing 0.3 m grid. Resampling does not create native detail.
- One CPU comparison scored 3,966 segments: 61 positive, 3,905 clear, 15,932 crops and 1,096 source ways. Positives belong to 25 ways. Expanded focused seeds found 18/18/19 in 20 (91.7% mean precision, AP 0.506), matched global controls 17/18/16 (85.0%, AP 0.465), and FloodNet 10/10/9 (48.3%). Original post-event found 2/20. The mean focused/global difference was 6.7 percentage points; no checkpoint was chosen using the test.
- The pre-inference supplement limits the queue to one checked segment per source way: focused 14/13/14 (68.3%), global 10/11/12 (55.0%), FloodNet 5/6/5 (26.7%). Report this alongside the 91.7% segment result. Three seeds reuse one event.
- Independent audits passed all 22 full rankings, top-20 and distinct-source-road exports, ID/label equality, sorting, AP, all 4,008 historical hashes, all 22 checkpoint hashes, and training/validation event/ID separation. Prior Florence verification passed without changes. Raw sources, checkpoint files and packed crops remain locally outside Git; exact manifests, hashes, protocol, figures and selected evidence are tracked.
- Ten reviewed examples distinguish gains, complementary old-model hits, false alarms and localized partial-road misses. Some mapped positives border visibly dry pavement; preserve these proxy-target disagreements. See VALENCIA_RESULTS.md and results/valencia/review/README.md. Current state: COMPLETE AND FROZEN, with results/valencia/frozen_outputs.json locking the new outputs. Keep Valencia outside future fitting and selection. Next: directly checked local road targets across events; investigate localized pooling on development data and use a different untouched event for the next test.

Rank known roads for verification after a flood using labeled historical imagery. The decision budget is 20 segments. The research comparison is image change versus a frozen post-event encoder versus the same encoder with paired imagery.

## Architecture

- `fetch.py` downloads the public SpaceNet 8 Germany archive and verifies its SHA-256. The extracted dataset is under `data/Germany`.
- `dataset.py` resolves the official mapping, freezes the geographic split, applies SpaceNet road and label rules, aligns image pairs, audits duplicate geometry and source IDs, and caches 128-pixel crops.
- `benchmark.py` caches pooled MobileNetV3-Small features, selects model settings on validation data, and writes held-out predictions and metrics. Both deep baselines train a 64-feature logistic head.
- `export_demo.py` packages saved results and imagery into a standalone browser demo. `run.py` exposes the pipeline stages. Setup and the protocol are in `README.md`.

## Completed milestones

- Verified archive SHA-256 `2401e167864cd94637d4a88068311edf1f06218f74ccc9641291d724c918a737`. Archive size was 1,357,293,885 bytes and extraction was 1,824,674,858 bytes.
- Rendered and visually checked aligned train examples. Flooded `way/847406279` is from tile `0_18_63`. Unflooded `way/847402035` is from tile `0_15_63`. Both include original image IDs.
- Froze west/train, central/validation, and east/test. Source annotation counts were inspected for split feasibility before fitting any model. Verified 202 mapped tiles, 20 excluded boundary tiles, zero overlapping pre-grid footprints, and zero eligible source IDs spanning splits.
- Preprocessed 825 eligible segments into 6,083 paired crops in 164.8 seconds on the local machine. Train has 385 segments (95 flooded), validation 207 (43 flooded), and test 233 (84 flooded). No unexpected flood values were found.

- Verified the exported demo in Edge over localhost. Method switching preserves the 20-road budget, queue selection updates the map and evidence, and label reveal matches the saved metrics. All loaded assets came from the export.

## Experiments

Germany east was the only held-out area. The three methods scored the same 233 eligible segments, of which 84 were labeled flooded.

| Method | Flooded found in 20 | Precision at 20 | Recall at 20 | Average precision |
| --- | ---: | ---: | ---: | ---: |
| Image change | 4 | 20% | 4.8% | 0.377 |
| Post-event model | 15 | 75% | 17.9% | 0.674 |
| Paired-image model | 10 | 50% | 11.9% | 0.476 |

The paired model found five fewer flooded segments than the post-event model and six more than image change. Validation selected the median-adjusted image-change score and L2 regularization C = 0.1 for both heads. Feature extraction took 178.6 seconds, including the first weight download. Fitting and validation selection took 0.43 seconds. The crop and evidence cache used 439 MB before demo export. Checkpoints and the embedding cache are under work/. Verified that CSV ranks and independent top-20 label counts match the metrics. A rerun with cached embeddings in the isolated environment produced byte-identical predictions.

### Held-out error review

- Paired false positive, way/847406367, tile 0_42_58, paired rank 2. The crop changes from dark and textured to brighter and blurrier. The road itself is hard to distinguish. Illumination or spatial-resolution differences are plausible confounders.
- Paired miss, way/847406832, tile 0_40_60, paired rank 23. A broad, pale area appears beside the road in the after crop. The annotated line follows its edge. Pooling the crop into one embedding could make an on-road signal hard to distinguish from adjacent change.
- Paired-only hit, way/847406371, tile 0_39_62, paired rank 1 and post-event rank 94. It illustrates that the paired model added some useful candidates even though its total was lower.

The overlays show the visible evidence. The explanations are hypotheses about the errors. The results describe one held-out area within a single event.

### Paired-model follow-up

- Audited the saved test rankings and paired crops. The shortlists shared five segments. The paired model dropped 11 flooded roads and gained six, and 52 of 84 flooded roads ranked lower. The visual evidence and all rank shifts are linked in `FOLLOWUP.md`.
- Added `followup.py` and `road_features.py` for read-only holdout diagnosis and development-only training. Candidate heads preserve a post-event branch and regularize road-focused temporal features. The selected candidate masks suspected black fill and approximates a common native resolution in its temporal branch.
- On the original 207-road validation set, the selected candidate found 13 of 20 (65% precision, 0.528 AP). Original paired found 6 (30%, 0.310 AP) and original post-event found 12 (60%, 0.546 AP). The shortlist gain did not hold within the eastern validation strip. Results are development estimates.
- Outputs are under `results/followup/` and the fitted development head is under `work/followup/`. The original Germany split, predictions, and metrics retain their original hashes. The follow-up produced no revised test scores.

### Louisiana East external test

- Evaluated the original post-event and selected revised paired checkpoints on the full SpaceNet 8 Louisiana East area with no Louisiana fitting or tuning. Both scored the same 2,704 eligible roads, including 558 labeled flooded. Used one budget of 20 for the region.
- The revised paired model found 12 of 20 (60% precision, 0.492 AP), versus 11 of 20 (55%, 0.409 AP) for the original post-event model. The lists shared 15 road segments.
- Verified the full ranked exports and both top-20 CSVs against the metrics. The original Germany split, manifest, predictions, metrics, and checkpoint hashes matched the frozen reference. The external protocol, metrics, and rankings are under `results/louisiana/`. Reproduction commands are in `README.md`.

- Audited the Louisiana shortlist difference from frozen ranks. Nine flooded segments were shared, three were paired-only, and two were post-event-only. Regenerated aligned evidence for all ten unique shortlist picks in `results/louisiana/review/` and verified both evaluations by hash.

### Rutgers GPU setup

- Connected to Rutgers CS WebLogin as aks291 and opened iLab1. Slurm successfully allocated an NVIDIA RTX A4500. Rutgers Python 3.13 supplies PyTorch 2.13.0+cu126.
- Added finetune.py, train_ilab.sbatch, and ILAB.md. Both post-event and paired training paths completed one CPU epoch with validation and checkpoint exports. The GPU experiment fine-tunes the encoder's last three blocks with early stopping on the original Germany validation group.
- Packaged the 592 eligible Germany development roads and their crops for transfer. Both published evaluation hash sets were verified against the original audit.

- Rutgers Slurm job 1356620 completed successfully with exit code 0:0 in 1 minute 12 seconds on iLab2 with an RTX A4500. Both runs saved best.pt, config.json, history.json, and validation_predictions.csv under /common/users/aks291/after-the-flood/work/finetune/1356620-post and 1356620-paired. Artifacts currently reside on Rutgers storage.

### GPU results analysis

- Downloaded and archived job 1356620's histories, configurations, and validation predictions. The post-event checkpoint selected epoch 5 and found 14/20 (70%, AP 0.601), compared with the original post-event model's 12/20 (60%, AP 0.546). The paired checkpoint selected epoch 2 and found 11/20 (55%, AP 0.420), below the revised frozen paired model's 13/20 (65%, AP 0.528).
- The GPU paired implementation uses whole-crop fusion and does not include the revised frozen model's road focus or resolution matching. Training loss continued decreasing while its validation performance declined after epoch 2. Candidate conclusions are limited to this implementation, validation area, and seed.
- Reloaded both checkpoints locally. Top-20 segment sets and hit counts matched the saved GPU predictions. Small CPU/GPU score differences are quantified in results/gpu_analysis/analysis.json. Both published evaluation hash sets matched the original audit.
- Added GPU_RESULTS.md, analyze_gpu.py, and the comparison chart. The downloaded checkpoints are under work/finetune/rutgers/. The archived analysis is under results/gpu_analysis/.

### Repeat controls and additional data

- Rutgers job 1356789 completed post-event seeds 2027/2028 and matched frozen-encoder controls for 2026/2027/2028. Each group found 14, 15, and 15 flooded roads in 20 validation checks, with mean precision 73.3%. Encoder updates added zero hits for each matched seed. All encoder state tensors stayed unchanged in the controls.
- Rutgers job 1356821 downloaded the official FloodNet release and prepared 6,492 road patches from 850 of its 1,445 official training images. It trained two auxiliary epochs and then fine-tuned on Germany with seed 2026. The selected checkpoint found 17/20 (85%, AP 0.644) on Germany validation, versus 14/20 for that seed without FloodNet. This is a selected one-seed development estimate.
- Downloaded all checkpoints and metadata. The expanded checkpoint's local reload matched the saved top-20 segment set and hit count. Source data hashes, archived predictions, encoder verification, and comparisons are under results/data_experiments/. All 3,817 pre-existing result-file hashes were checked.
- Added DATA_EXPERIMENTS.md, prepare_floodnet.py, analyze_repeats.py, repeat_ilab.sbatch, expanded_ilab.sbatch, and the interactive Rutgers submission/download helper. Raw FloodNet data remains on Rutgers storage, outside Git.

### FloodNet seed replication

- Rutgers Slurm job 1357051 completed seeds 2027 and 2028 on iLab2 with an RTX A4500. The existing Germany development and FloodNet manifests passed checksum checks before training.
- New selected checkpoints found 16/20 each (80%). Across seeds 2026/2027/2028 the results are 17/16/16, or 81.7% mean precision with 2.9 percentage-point seed SD. Mean AP is 0.635. Each seed improved over its Germany-only counterpart by 3/1/1 hits.
- The original 85% was the highest observed validation result. The repeatable validation range was 80–85%. The geographical strip disparity persists and a new independent geographic evaluation is still needed.
- Opened a live local iLab log view while training was active and streamed actual Slurm output in PowerShell. Downloaded checkpoints, histories, and scores under work/expanded_repeats/. Archived comparisons and the chart under results/floodnet_repeats/. Local reloads matched both saved top-20 segment sets.
- Checked all 3,845 pre-existing result-file hashes. Added FLOODNET_REPEATS.md, analyze_floodnet_seeds.py, and repeat_floodnet_ilab.sbatch.

## Independent Idalia evaluation milestone

- Selected Steinhatchee River, Florida, after Hurricane Idalia (2023-08-30), before target-label or score inspection. Pinned CRASAR-U-DROIDs revision 5b7d32ca39ec441edcf79390c04ff61a34763417 and all ten existing post-event checkpoint hashes in results/independent_idalia/protocol.json. No training or checkpoint selection used this area.
- Downloaded the 552,849,062-byte aerial orthomosaic and road/alignment annotations. Applied the publisher's nearest-vector vertex adjustment, nonzero road/polygon overlap flooding target, and fixed 0.3m/pixel crops. Excluded 23 unknown-label roads and 3 without eligible crops. Shared candidates: 321 roads, 37 flooded, 1,005 crops.
- FloodNet seeds 2026/2027/2028 found 0/3/2 of 20 (0/15/10%; mean 8.3%). Germany-only fine-tuning found 1/0/1 (mean 3.3%); matched frozen neural heads 1/1/1 (5%); original logistic post-event found 3 (15%). The 80–85% development result failed to transfer to this scene. Mean FloodNet AP 0.140 versus original 0.138 and Germany-only 0.091.
- This test changes geography, event, aerial image source, and annotation scheme together. It is a transfer stress test on one scene. Short and adjacent source road units are correlated. It cannot isolate a geographic effect or support broad deployment claims. No matching before-event imagery was supplied, so only post-event models were evaluated.
- Added independent_idalia.py, fetch_idalia.py, analyze_idalia.py, review_idalia.py, and INDEPENDENT_IDALIA.md. Saved all rankings, top-20 lists, source/crop hashes, deterministic error cases, and alignment QA under results/independent_idalia/. Raw data and crops remain under data/CRASAR_Idalia and work/idalia. Inference used local CPU without another GPU job.
- Verified every ranked export and top-20 count/AP, all ten checkpoint hashes, and all 3,860 pre-existing result-file hashes. Existing Germany, Louisiana, and validation evaluations are unchanged. Treat this Idalia test as frozen from now on.

## Next steps

- Prioritize diverse event-separated training data with harmonized road-flood targets and an overlap audit. Preserve all existing test geographies, including this Idalia scene, outside development data.
- Compare road-focused features, scale matching, hard negatives, and aggregation on separate development events before a future fresh-event evaluation. More epochs on the current data are not established as a solution.

## Session handoff

Update this file when a milestone is reached, an experiment changes the plan, or a long session ends with work in progress. Keep architecture, verification status, next steps, and open decisions current.

## Multi-event experiment preparation milestone

- User authorized road-focused multi-event training on Rutgers and comparison on a fresh event. Added MULTIEVENT_PLAN.md and separate results/multievent/; recorded hashes for all 3,894 historical result files and all ten existing post-event checkpoints.
- Fixed source inventory before Michael target inspection: original Germany train only (385 roads), four Harvey scenes, two Laura scenes; Ian official validation scenes for selection; earliest Michael Mexico Beach scene (2018-10-13) for one-time test. The initial protocol misidentified the 0827 scenes as Harvey; publisher metadata correction is preserved in supplement.json, with no scene/split changes. Entire Ida and Idalia events are excluded.
- Implemented multievent_data.py with verified downloads, published alignment, geometry-only masks, localized CRASAR crop training targets, duplicate/overlap checks, and separate test preparation. Test preprocessing requires a frozen six-checkpoint inventory first. Raw scenes total ~34.55 GB and download on Rutgers one at a time.
- Implemented matched RoadFocused/global variants in multievent_train.py. Each has 721,569 trainable parameters; road-weighted intermediate/final pooling plus global context, last three encoder blocks trainable. Three seeds per variant, max20 epochs, patience5; Ian mean scene AP then union hits20 selects models. Model init and sampling are matched by seed.
- Verified real Laura masks/crops visually: 47 roads, 28 flooded, 97 crops; seven dry crop portions from positive roads get localized negative training targets. Confirmed mask sensitivity/control invariance, correct gradient freezing, equal parameter counts, exact checkpoint roundtrip. Exported 385 Germany training roads/95 positive/2,710 post RGB crops and geometry masks under work/multievent/germany.
- Added multievent_evaluate.py for a single Michael comparison across six new models plus ten old baselines; reports achievable precision ceiling because few Michael flooding polygons exist. Added analyze_multievent.py to independently audit downloads and write MULTIEVENT_RESULTS.md only after completion.
- Added multievent_ilab.sbatch and rutgers_multievent.py. The launcher uploads a checksummed package, requests terminal-hidden Rutgers login, streams Slurm logs, downloads all artifacts, and generates the audited comparison. Resume monitoring uses --resume JOBID without another submission. New outputs never overwrite historical evaluations.
- Current state: LOCAL PREPARATION VERIFIED; GPU JOB NOT YET SUBMITTED. BatchMode SSH is denied; user must enter Rutgers password in the provided PowerShell launcher. Do not claim training or comparison has completed until a job/result is observed. Continue from work/multievent/status.json and user-reported job ID when available.
- Metadata feasibility audit after split freeze found six positive Michael roads before crop eligibility, so precision at20 is capped at30% (potentially lower after filtering). Ian has only five positive roads before coverage filtering, making selection noisy. This is disclosed in MULTIEVENT_PLAN.md; neither event was substituted. User has been given the exact launcher command through a pending input request.

## Multi-event job 1357111 failure and recovery

- Job 1357111 was submitted and allocated an RTX A4500, then failed with exit 1:0 before data preparation: PIL was absent from the child virtual environment. The child inherited base Python packages, not the parent Rutgers venv's packages. No model training or Michael inference occurred.
- Added multievent_runtime.py to create a private environment and raw raster cache on job-local storage, explicitly bridge the working Rutgers package locations, pin Pillow12.0/NumPy2.3.3, disable pip caching, and verify all imports, CUDA forward, and prior checkpoint/logistic loading before any raster download. Preflight logs actual versions and paths. It requires >=16GiB job-local free space outside the shared project filesystem. Persistent derived crops and checkpoints remain in the project; old data and failed environments are preserved.
- Fixed freeze_checkpoints resolving a relative run path before computing project-relative checkpoint paths. Added test_multievent_recovery.py; real child-env package import, guarded scratch cleanup, six-checkpoint relative-path freeze, and all 3,894 prior-result hashes passed locally. GPU preflight remains unverified until the new Rutgers job runs.
- Updated launcher uploads to include the runtime bootstrap, report quota rather than equating df free space with account quota, remove only the just-extracted transfer archive, retain failed job IDs, and download runtime/preflight evidence on completion. Source inventory, training/validation/test splits, seeds, and scientific selection rules remain unchanged.
- Failure archived under results/multievent/failures/1357111.json; local recovery evidence under results/multievent/recovery_verification.json. Current state: FAILED INITIAL JOB, RECOVERY READY FOR NEW AUTHENTICATED SUBMISSION. Re-run rutgers_multievent.py without --resume to submit the correction; --resume 1357111 only monitors the failed job. No completed training or test comparison exists yet.

## Job 1357137 quota failure and project-volume recovery

- User supplied the full log. Job 1357137 passed Pillow/NumPy/geospatial imports, CUDA road-model forward on RTX A4500, and prior neural/logistic checkpoint loading with PyTorch2.13.0+cu126. It then hit EDQUOT122 downloading the first 3.99GB raster into /tmp. No preprocessing, new training, or held-out inference completed. The owned scratch directory was cleaned.
- Actual quota report: local /tmp hard quota about2GiB despite88GiB filesystem free; /common/users used13,464MiB of100GiB; home used2,520MiB of50GiB. Earlier interpretation of the banner's2.46GB as remaining quota was wrong; it was home usage. The large project volume has ample quota for one raster at a time.
- Moved only raw downloads back to project data/multievent. The private environment stays temporary/local. Runtime now matches df filesystem identity to numeric quota -w -v records, requires >=16GiB effective disk/quota headroom for raw data and >=512MiB for the environment, and fails before download if quota cannot be determined. Storage exhaustion stops immediately with the real error instead of retrying/checksum failure. Existing data/models/evaluations remain intact.
- Regression tests cover nested package inheritance, project raw-storage retention during bounded environment cleanup, wrapped NFS quota records, lower hard quota, fail-fast EDQUOT, and relative checkpoint-freezing paths. Preserve previous recovery_verification.json; new evidence uses quota_recovery_verification.json. Failure/preflight archived in results/multievent/failures/1357137.json.
- Current state: FAILED AT FIRST DOWNLOAD, QUOTA RECOVERY READY FOR NEW AUTHENTICATED JOB. Scientific protocol, splits, checkpoint selection and all previous evaluations remain frozen. Run rutgers_multievent.py normally for a new job; --resume cannot restart 1357137. No new model comparison is available yet.

## Multi-event GPU result milestone

- Rutgers job 1357150 completed all six runs and the one-time Michael test. Road-focused precision averaged 13.3%, versus 3.3% for the matched global control. 282 candidates, 6 flooded. All 3,894 prior result hashes are unchanged. See MULTIEVENT_RESULTS.md and results/multievent/heldout/. Keep Michael frozen from this milestone onward.
- Verified the downloaded artifacts independently with analyze_multievent.py --job 1357150 --verify-only: all sixteen rankings/top20 lists/AP, six selected checkpoint epochs against Ian histories, all model/manifest hashes, event/ID separation and frozen Michael bytes passed. This command is now read-only for completed runs.
- Training used1,541 road segments/379 positive/4,602 crops from Germany385, Harvey526 and Laura630. Ian validation has1,541 roads but only5 positives, so selection remains fragile. Focused mean recall44.4% versus global11.1%; gains2/3/1 hits by matched seed; mean AP0.159 versus0.054. Old FloodNet seeds found0/0/0. Raw precision ceiling30% on this six-positive event does not remove the17–18 false alarms per20 checks.
- Reviewed all six positive-road rank shifts. Focused models consistently add road237d9045; all miss6797da18 that the original model catches at rank6. Some positives share endpoints, limiting independence. Saved report explains these gains/failures and the model's known-geometry/manual-alignment assumptions. No new inference was run on any protected evaluation.
- Current state: COMPLETE, RESULTS DOWNLOADED AND VERIFIED. Keep all existing tests, including Michael, frozen. Next research priority is a larger event-separated development validation set with more positives before another fresh-event test; no further GPU submission is required for this completed experiment.

## Event expansion research and implementation in progress

- User authorized more independent flood events, broader validation, retraining on Rutgers and a new event test. All 3,948 pre-existing result files/checkpoints are protected under results/event_expansion/historical_reference.json and the new protocol. No new job submitted yet.
- Audited the same pinned CRASAR release for all25 Ian road scenes: 240 positive source lines before image eligibility and spatial deduplication, versus5 in the old validation. Ian imagery totals87.9GB but one source raster is retained at a time. Added inventory_expansion.py and results/event_expansion/ian_inventory.json.
- Found Inundation2Depth, DOI10.5281/zenodo.17308287: nine Matthew2016 sites and three Florence2018 sites with RGB and visually reviewed flood extents. The user explicitly selected extent-derived road labels for the new test, understanding these measure mapped road inundation exposure rather than human road-specific truth/passability. Source extents are model-assisted and visually corrected. Road geometry is the pre-event2016 Census TIGER snapshot, pinned eight county ZIP SHA256s.
- Froze results/event_expansion/protocol.json before inspecting Florence targets or model results: train from ImageNet on Germany original train, Harvey and Matthew; validate on all Ian scenes plus Laura; reserve all Florence sites for test. No old Laura-trained checkpoint initializes the new models. Existing16 models will be compared only on Florence, alongside six new road/global matched seeds. Validation selection averages AP equally across Ian/Laura, with mean event hits20 as tie-break.
- New source archive Raw Data.zip is13,125,756,399 bytes, MD5 314b586c1d29067c8b5f539560cb3288. It contains nested Full Scenes.zip and Tiles.zip. A bounded HTTP-range directory probe confirmed this. A full Tiles directory stream was stopped without writing data because sequential transfer was too slow; a4MiB compressed prefix probe confirmed Full Scenes/Curvature/Chinquaqin.tif and Goldsboro1.tif. A Chinquaqin filename alias is pinned. Runtime discovers all12 scene image/extent pairs, refusing ambiguous/missing layouts before training. It never reads Florence target arrays before six checkpoint hashes are fixed.
- Added extent_roads.py (parallel range download, archive digest, verified TIGER roads, georeferenced conservative exposure targets/crops/masks) and expanded_events.py (read-only reuse of old train/val crops, all Ian scenes, physical overlap dedup/conflict exclusion, role audit and minimum50 retained validation positives/10 per event). Source/derived hashes are recorded. Matthew positives require>=5m and>=10% flood overlap; negatives require zero; ambiguous overlaps are excluded. Training crops have localized targets; geometry masks never use flood labels.
- Common modules accept FLOOD_EXPERIMENT=event_expansion; defaults preserve the original multievent namespace. Added event-balanced selection, support for the six old road/global checkpoints in the comparison, and new report path EVENT_EXPANSION_RESULTS.md. No old evaluation output was regenerated.
- Added CPU-only expansion_data_ilab.sbatch and dependent expansion_train_ilab.sbatch to avoid holding a GPU during data download. Reuses the verified nested-environment fix; per-user quota and filesystem headroom32GiB are checked on /common/users, with only the small venv in /tmp. Added rutgers_expansion.py to upload/submit/stream/download/audit both jobs with one hidden password prompt. It cancels only its dependent pending GPU job if data preparation fails.
- Local test_event_expansion.py passed synthetic georeferencing/extent labels, conservative boundary handling, flood-label-independent masks, spatial dedup/conflict handling, event-balanced validation and unchanged-model gradient checks. Real Census geometry read check and final packaging/checks still in progress. Next: finish layout/footprint safeguards and package, update EVENT_EXPANSION_PLAN.md, then request Rutgers terminal login for submission. Do not claim retraining or new test results yet.
- Preparation milestone completed: real Census geometry parsed34,912 eligible source lines; all local tests and both Bash scripts passed checks. Matthew/Florence footprint overlap is checked from RGB headers without opening Florence target arrays. Each declared source site must contribute eligible roads; missing layout/classes stops the CPU job and prevents GPU execution. The verified package stages16 old checkpoints and new source metadata, with no protected test imagery in training manifests. Original Michael results passed read-only verification after shared code changes.
- Added EVENT_EXPANSION_PLAN.md with the complete protocol, label-standard caveats, source attribution, storage/CPU/GPU separation and the single-login launcher command. Current state: PREPARED AND LOCALLY VERIFIED, AWAITING RUTGERS LOGIN FOR TWO DEPENDENT JOBS. User should run rutgers_expansion.py and report both data_job and gpu_job IDs. Actual expanded counts and new results are pending; do not describe raw annotation counts as deduplicated validation counts.

## Expansion jobs submitted; monitoring disconnected

- User submitted CPU data job1358081 and dependent GPU job1358082. Supplied log shows data preparation progressing through Ian scenes (Boone and DIRT completed; Iona Point downloading). Last observed scheduler states were data RUNNING0:0 and GPU PENDING0:0.
- The local monitor exited with paramiko SSHException "SSH session not active" during a scheduler query. This exception handler only records the error and closes the local connection; it did not cancel either Slurm job. Their current states still require a fresh authenticated query. Do not submit duplicate jobs or restart training based on this monitor error.
- Continue monitoring/downloading the existing jobs with rutgers_expansion.py --resume 1358081 1358082. The command requests a hidden Rutgers password again, skips packaging/upload/submission, and reconnects to the existing jobs. No scientific protocol or evaluation changed.

## Multi-event GPU result milestone

- Rutgers job 1358082 completed all six runs and the one-time Hurricane Florence 2018 test. Road-focused precision averaged 100.0%, versus 100.0% for the matched global control. 66 candidates, 65 flooded. All 3,948 prior result hashes are unchanged. See EVENT_EXPANSION_RESULTS.md and results\event_expansion/heldout/. Keep Hurricane Florence 2018 frozen from this milestone onward.
- Both data1358081 and GPU1358082 jobs completed0:0; the helper downloaded and audited all artifacts. Read-only independent verification also passed all22 rankings, six selected epochs/hashes,16 old checkpoint hashes, event/ID separation and frozen Florence outputs. Current work/event_expansion/status.json says DOWNLOADED_AND_AUDITED.
- Interpretation is crucial: Florence has65 positives and1negative (98.5% positive). Random20 checks find19.70 positives on average and achieve20/20 with probability46/66=69.7%. All22 models got20/20; near1 AP and100%P20 cannot identify a best model or establish reliable generalization. Source sites: Hancheys40/40, Chinquapin19/20, Wallace6/6. Only10 additional fragments were excluded under preregistered short/ambiguous/coverage rules. No test inputs, labels, criteria or predictions were changed after results.
- Final development counts: training2037 roads/1037 positive/26610 crops, validation17364 roads/255 positive/25003 crops (Ian227+Laura28),491 spatial groups collapsed/excluded. This validates the data-expansion milestone, while test discrimination remains unresolved. Keep all prior and Florence evaluations frozen; next research should predesignate mixed flooded/clear areas with enough independent negatives, without retroactively changing this result.
- Updated EVENT_EXPANSION_RESULTS.md with prevalence baseline, label-standard qualifications and limitations. Training and this experiment are COMPLETE; no more GPU time is needed to finish them. No ResNet/EfficientNet runs have occurred.
