# Multi-event road-focused GPU experiment

Status: Rutgers job **1357150 completed** all six GPU runs, the one-time Michael test, download, and verification. Road-focused models found 3/3/2 flooded roads versus 1/0/1 for matched global controls. See [MULTIEVENT_RESULTS.md](../results/MULTIEVENT_RESULTS.md). The failed-job sections below preserve the setup history; no new submission is needed to inspect the completed results.

The goal is to improve the ranking of genuinely flooded roads during a new event, within a budget of 20 inspections. The previous 80–85% Germany validation precision fell to 0–15% on the frozen Idalia test. This experiment tests whether diverse events and explicit road geometry improve transfer. A matched whole-crop control separates the effect of road focus from the effect of using the new training data.

## Event separation

| Role | Data | Use |
| --- | --- | --- |
| Training | Original Germany west training roads | Exactly 385 eligible segments; no Germany validation/test examples |
| Training | CRASAR Harvey: four published road scenes | All four `0903`/`0904` scenes |
| Training | CRASAR Laura: two published road scenes | `0827-A-01` and `0827-B-02` |
| Validation | Hurricane Ian | Both official CRASAR validation road scenes: Harlem Heights and Ft Myers Beach LCSO; no Ian training |
| New held-out event | Hurricane Michael, Mexico Beach | Earliest dated published road scene, October 13, 2018; one shared top-20 budget |
| Protected historical evaluations | Germany holdout and validation, Louisiana East, all Idalia imagery | Excluded from the new fitting and checkpoint selection |

All source paths and metadata are pinned to CRASAR revision `5b7d32ca39ec441edcf79390c04ff61a34763417`. Scene selection and test rules were saved before inspecting Michael annotations or model scores. A later label-feasibility check found six positive Michael source roads before image eligibility, alongside 288 negative roads. Therefore precision at 20 can be at most 30%, and may be lower after coverage filtering. The final report will include that ceiling and recall. A different test event will not be substituted based on results. Ian has only five positive source roads before coverage filtering, all in Harlem Heights; this makes checkpoint selection noisy and limits the strength of the experiment. These counts are recorded in [metadata preflight](../../results/multievent/metadata_preflight.json).

The initial protocol mistakenly grouped two `0827` scenes with Harvey. The publisher's UAS event metadata identifies them as Laura; this correction is explicit in `supplement.json`, with the original protocol retained and hashed. The scene paths, validation event, and test event did not change. One publisher date field for `0827-B-02` is inconsistent; both Laura scenes are conservatively grouped into the same event. [CRASAR dataset and license](https://huggingface.co/datasets/CRASAR/CRASAR-U-DROIDs) · [Road assessment methods](https://github.com/CRASAR/CRASAR-U-DROIDs-RDA).

## Model and training

The model takes post-event RGB and a mask derived solely from the known road centerline, buffered by four meters. Its mask contains no flooding labels. MobileNetV3-Small produces intermediate and final feature maps. Geometry-weighted pooling focuses on road features, while a global feature branch retains surrounding context. A 64-unit neural head combines these features.

The control has the same architecture, initialization seeds, trainable parameter count, data, and training settings. It replaces every geometry mask with ones, so its pooling covers the full image. Both models have 721,569 trainable parameters.

Six runs are planned: road-focused and control for seeds 2026, 2027, and 2028. Each starts from ImageNet weights. The last three encoder blocks and classifier train; BatchNorm statistics stay frozen. AdamW uses encoder learning rate 1e-5, head learning rate 1e-3, weight decay 1e-3, and gradient clipping at norm 1. Maximum 20 epochs, patience 5, batch size 32.

Training balances event and source-road class, with one randomly chosen crop per sampled road. RGB and geometry masks receive the same flips and right-angle rotations. CRASAR training crops use a localized target: flooding polygons must overlap the portion of the source road within that crop. This avoids teaching every dry crop of a partially flooded road as positive. Germany's annotations supply source-road targets, which are retained. These training labels never enter the geometry masks.

Checkpoint selection uses mean per-scene AP on Ian, then the union-event flooded count at 20. The six selected checkpoint hashes must be written before the Michael test data is prepared or scored. Every model averages crop logits over a source road, using the predeclared aggregation rule. The final comparison also scores all ten existing post-event checkpoints on the same Michael candidates. Paired models lack corresponding before imagery here.

## Data and verification

The job downloads approximately 34.55 GB directly to Rutgers, one scene at a time. It verifies image LFS SHA-256 and annotation Git-blob hashes against pinned repository metadata. Each raw raster is removed only after derived crops and source provenance have been saved. Raw rasters use `/common/users/aks291/after-the-flood/data/multievent`, on the project volume. Before downloading, the compute-node preflight checks both filesystem free space and the matching per-user quota, requiring at least 16 GiB of effective headroom. The small temporary environment remains local, with its own quota check. Derived crops, checkpoints, and metadata remain in the project. The job requests one GPU, 24 GB RAM, and six hours. [Rutgers Slurm documentation](https://resources.cs.rutgers.edu/docs/scheduler-for-gpu-jobs/).

The pipeline applies the publisher's nearest-vector road alignment. It resamples aerial RGB to 0.3 m/pixel, samples 128-pixel windows at intervals no greater than 25 m, requires 85% valid imagery and at least 25 valid road-mask pixels, and excludes roads with unknown annotations. Road targets mean any partial or total flooding; obstruction without flooding is negative for this task. Within-event duplicate geometry is removed using canonical coordinates snapped to one meter. Cross-split scene footprints are checked for overlap; the protected Idalia footprint and the entire Ida event are excluded.

Local verification used the real Laura scene `0827-B-02`: 47 eligible roads, including 28 positive source roads, with 97 crops. Seven crops from positive source roads had no local road flooding, confirming why localized training targets matter. Both model variants passed gradient and parameter-freezing checks and exact checkpoint save/reload checks. The road mask changed the focused model's logits and left the global control unchanged. Germany export contains exactly the 385 original training segments, with 95 positive and 2,710 post-event crops. RGB/mask overlays were visually inspected.

All 3,894 pre-existing result files are protected by recorded hashes. Existing model checkpoints are read-only baselines, uploaded under a new staging directory. New GPU outputs go under `work/multievent/runs/JOBID/`; new held-out results are separate from every earlier evaluation.

## Submit and watch

The tested launcher packages the experiment, requests a password locally through hidden terminal input, uploads verified files, submits Slurm, streams actual training logs, and downloads the six models and all held-out predictions. It then audits the comparison and writes `MULTIEVENT_RESULTS.md`. Passwords are not saved.

```powershell
& "C:/Users/aravi/OneDrive/Documents/Computer Science/Deep Learning/FP/.venv/Scripts/python.exe" "C:/Users/aravi/OneDrive/Documents/Computer Science/Deep Learning/FP/rutgers_multievent.py"
```

Keep that PowerShell window open. If monitoring disconnects after a job number appears, resume without submitting another job:

```powershell
.\.venv\Scripts\python rutgers_multievent.py --resume JOBID
```

After download, the analysis checks all 16 rankings and top-20 lists, shared IDs and labels, AP, selected checkpoint hashes, data-manifest hashes, and all historical evaluations. It records source/crop provenance, test input QA, seed comparisons, and the achievable precision ceiling. The existing evaluations remain unchanged regardless of whether the new model improves.

The design compares performance across three random seeds on one new event. It does not turn those seeds into three independent geographic replications. Strong results would still need another fresh event and a satellite-domain evaluation before operational use. The fixed mean aggregation and weak Germany source-road labels remain limitations to investigate on future development data.

[Frozen protocol](../../results/multievent/protocol.json) · [Metadata correction and implementation details](../../results/multievent/supplement.json) · [Local verification](../../results/multievent/smoke_verification.json)

## Environment failure and recovery

Job 1357111 allocated an RTX A4500 and installed the requested geospatial dependencies, then failed with `ModuleNotFoundError: No module named PIL`. Creating a child environment with `--system-site-packages` did not expose the parent Rutgers virtual environment's installed packages. The first launcher also used filesystem free space as a storage check, which did not measure account quota. No dataset preparation, training, or new evaluation took place.

The revised bootstrap explicitly adds the working Rutgers environment's package locations to the isolated environment and pins Pillow 12.0.0 and NumPy 2.3.3 alongside the geospatial dependencies. It reuses installed CUDA PyTorch rather than downloading another large PyTorch installation. A runtime preflight imports every required package, runs the road model on CUDA, and loads a previous neural checkpoint and logistic head before the first raster download. It saves package versions, locations, GPU identity, and temporary storage checks. This GPU preflight passed on Rutgers in job 1357137 and will repeat before each new run. Local regression checks alone do not establish cluster success.

The first recovery placed the environment and raw cache in a uniquely marked temporary directory outside the project filesystem. This passed package and CUDA checks in job 1357137, but the raw download hit `/tmp`'s per-user quota. The revised recovery keeps only the small environment there, and uses quota-checked project storage for raw rasters. Pip's download cache stays disabled. The exit handler removes only its marked temporary environment; source rasters are removed individually after verified preprocessing. Historical data, models, evaluations, and the original failed environment remain preserved. The launcher reports quota information, removes only its newly uploaded transfer archive after extraction, and retains failed job IDs in its status file.

A separate checkpoint-freezing bug was corrected: relative run-directory arguments are now resolved before converting checkpoint paths to project-relative paths. Local regression tests exercised a real child environment importing Pillow/PyTorch from its parent, bounded scratch cleanup, and freezing six checkpoints using a relative run path. All 3,894 historical hashes still match. [Recovery verification](../../results/multievent/recovery_verification.json) · [Failed job record](../../results/multievent/failures/1357111.json).

Run the same launcher command above to submit the correction as a new job. `--resume 1357111` can only inspect the already-failed job; it cannot restart training. The data splits, scientific protocol, seeds, model architecture, and held-out Michael scene are unchanged.

## Local-disk quota failure in job 1357137

The supplied quota report shows local storage usage of 12 KiB against a roughly 2 GiB hard limit, `/common/home` usage of 2,520 MiB against 50 GiB, and `/common/users` usage of 13,464 MiB against 100 GiB. The login banner's 2.46 GB value described home usage; the earlier interpretation as remaining quota was incorrect. Large filesystem free space does not bypass the per-user local quota.

The new runtime matches `df -P`'s filesystem to numeric `quota -w -v` records and uses the smaller of disk free space and quota headroom. Unknown quota information stops the job before large downloads. The regression tests cover wrapped NFS quota records, a hard limit lower than the soft limit, project-volume raw storage surviving temporary-environment cleanup, and immediate failure on EDQUOT without three download retries or a misleading checksum error. No source selection or scientific protocol changed.

[Actual GPU preflight and quota failure](../../results/multievent/failures/1357137.json) · [Quota recovery regression checks](../../results/multievent/quota_recovery_verification.json)
