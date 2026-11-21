# Train for twenty distinct-road checks

Status: **registered, locally verified and packaged; awaiting Rutgers login.** No experiment GPU training or new-event inference has run. Small CPU smoke checks used only Germany's original training partition.

Confirmed scheduler correction: Rutgers rejected the explicit CPU count before allocating a job. All three scripts now omit `#SBATCH --cpus-per-task=4`, retaining OMP_NUM_THREADS=4 for library threads. Recovery verifies the existing upload and applies only this exact script change before submission, after checking that no previous run exists. See `results/distinct_roads/scheduler_amendment.json` for original/corrected hashes. This changes scheduler compatibility, not the scientific protocol.

Submission update: the upload was verified on Rutgers, but the launcher failed parsing the first Slurm response before saving a job ID. Subsequent accounting returned only older experiments, with no distinct-road job. Use `rutgers_distinct.py --recover-submission`, not ordinary submission. It verifies uploaded bytes and recovers uniquely matching jobs. When accounting has no such jobs, it also checks the live queue and experiment files; it submits the first job only when those checks find no existing run. Ambiguous jobs or existing experiment artifacts stop fresh submission. No GPU/test job has yet been confirmed. The corrected launcher prints and persists combined Slurm stdout/stderr and recovery diagnostics.

The objective is the precision of a queue containing one checked location from each of twenty different source roads. Sort locations by score and retain only the first location per source way. Count that selected location's label; do not credit flooding elsewhere along its parent road. Source ways can still be portions of the same named street.

## Data and preservation

The frozen protocol records all **4,105 existing result-file hashes** and all **22 existing checkpoint hashes**. Germany, Louisiana/Ida, Idalia, Michael, Florence and Valencia evaluations stay unchanged. In particular, Ida was rejected as a supposedly new event because SpaceNet Louisiana already represents Hurricane Ida. No Ida images or labels enter training or selection.

Reuse the original permitted development imagery and labels, with source-road identity matching and exclusions registered before GPU fitting:

| Role | Event | Retained labeled locations | Source roads | Positive source roads |
| --- | --- | ---: | ---: | ---: |
| Train | Germany 2021, original west partition only | 385 | 225 | 60 |
| Train | Harvey 2017 | 437 | 148 | 61 |
| Train | Matthew 2016 | 1,126 | 1,119 | 684 |
| Validate | Ian 2022 | 8,355 | 2,441 | 93 |
| Validate | Laura 2020 | 487 | 48 | 12 |
| New test | Rio Grande do Sul, Brazil, May 2024 | 2,747 before crop eligibility | 1,471 | 210 |

Training retains 26,519 crops; validation retains 16,445. Germany retains its source OSM identifiers; Matthew retains Census LINEARID identifiers for training. For CRASAR development scenes, original unadjusted geometry is matched to a pinned retrieval-time OSM reference solely to recover parent identities of already fixed publisher candidates. This does not supply imagery, targets, or additional candidate roads. Match coverage must exceed 80% within 8m, median distance must be at most 5m, and close competing matches are excluded. Original geometries shorter than 10m are excluded. The changed grouping/exclusions are disclosed; development map segmentation can differ from the historical map.

Validation selects checkpoints by **mean per-event precision at twenty distinct-road checks**, then mean full-location AP, then earliest epoch. Laura has only twelve positive parent roads, so its precision ceiling is 60%; the two-event macro precision ceiling is 80%. Do not misread that ceiling as model failure. AP remains a secondary full-location ranking metric, not a distinct-road AP.

## Nine matched runs

Keep the existing RoadFocused MobileNetV3-Small architecture, geometry-only road masks, trainable last three encoder blocks and frozen BatchNorm. Each seed starts from its previously development-selected expanded-road checkpoint; all three methods within that seed share identical initial weights.

| Method | Pool crop evidence for a location | Additional objective |
| --- | --- | --- |
| `mean_bce` | Mean crop logits | Matched bag-training control |
| `top2_bce` | Mean of the two strongest crop logits | Test whether localized flood evidence survives pooling |
| `top2_rank` | Same two-crop pooling | Penalize positive/clear ranking mistakes using the four highest-scoring clear bags in the same training event |

Every method receives bag BCE plus 0.5 times BCE on known localized crop labels. The ranking variant adds 0.25 times pairwise softplus loss with margin1. Germany's weak source-road labels do not become fabricated localized labels. Positive training bags include a known positive crop when available; inference always scores every crop.

Use three seeds, 2026/2027/2028. Batches balance events and positive/negative parent roads, with at most one location from each parent in a batch. Up to eight crops form a training bag. AdamW uses encoder LR3e-6, head LR3e-4, weight decay1e-3 and gradient clipping1. Maximum12 epochs,128 batches per epoch, patience4. Select the recommended method family by the three-seed mean validation criterion **before** preparing the new test. Evaluate all nine models and all22 previous checkpoints without choosing a test winner.

Existing development PNGs are verified against their original hashes and cached once as uint8 RGB/masks on the GPU across all nine runs. About2.8GB is needed for cached pixels; the code requires an additional5GiB GPU headroom. No test observations enter this cache.

## New Brazil test

Use the complete two-tile cloud-free public WorldView-3 footprint from **8 May 2024,13:24:13UTC**, inside the official [CEMS EMSN194 Porto Alegre AOI](https://mapping.emergency.copernicus.eu/activations/EMSN194/). The imagery has approximately0.34m native GSD and a0.305m distributed grid; model inputs remain128×128 at0.3m. Copyright Maxar, [CC-BY-NC-4.0 Open Data](https://maxar-opendata.s3.amazonaws.com/events/Brazil-Flooding-May24/collection.json).

The [CEMS published analysis](https://riskandrecovery.emergency.copernicus.eu/EMSN194/reporting/) provides a **model-assisted P06 exposure extent dated8 May22:00UTC**. There is an8h36m timing difference. These are extent-derived exposure proxies, not directly validated pavement flooding or road passability. Do not conceal this uncertainty.

Use actual OSM parent IDs from25 April2024, before the event. Cut100m units before label intersections; discard tails under10m. Require95% observed line length. Positives need at least5m and10% overlap with a5m-eroded flood extent. Clear targets must have zero overlap with its5m buffer. Exclude boundary ambiguity, tagged bridges/tunnels, and physical duplicate lines. Entire tiles with nonzero cloud percentage are excluded before any predictions. This conservative rule reduces boundary ambiguity but does not eliminate timing, model, registration or elevation errors.

The frozen metadata pool has296 positive and2,451 clear locations across1,471 source ways, including210 positive source ways. Crop checks must retain at least40 positive source roads and100 all-clear source roads, or stop before inference. No prevalence balancing or score-based area selection is permitted. Report an identical randomly ranked, one-source-road-capped queue baseline using20,000 fixed-seed permutations.

## Rutgers execution

Three dependent jobs keep image preparation off the GPU:

1. CPU: verify and prepare source-grouped development manifests.
2. GPU: train all nine runs, freeze checkpoints and the validation-selected family.
3. CPU: prepare the untouched Brazil inputs, compare all31 checkpoints, save evidence and freeze outputs.

The tested runtime inherits Rutgers CUDA packages, checks per-user quota, and removes only its own marked temporary environment. It retains project data. The launcher streams actual Slurm/epoch logs, verifies transfers, downloads checkpoint histories and rankings, and independently audits source-road counts, labels, sorting, AP, checkpoint epochs and validation-only family selection. Monitoring disconnection does not restart or cancel running training.

```powershell
& "C:/Users/aravi/OneDrive/Documents/Computer Science/Deep Learning/FP/.venv/Scripts/python.exe" "C:/Users/aravi/OneDrive/Documents/Computer Science/Deep Learning/FP/rutgers_distinct.py"
```

After all three job IDs exist, resume monitoring/downloading without resubmission:

```powershell
.\.venv\Scripts\python rutgers_distinct.py --resume DATA_JOB TRAIN_JOB TEST_JOB
```

Rutgers rejected unattended SSH authentication. Enter the password only in the hidden terminal prompt. Keep that terminal open to see training. Queue time and measured epoch time determine completion; the GPU request permits up to eight hours, rather than claiming an unmeasured duration.

Local checks passed the complete train/validate/checkpoint paths for all three methods on original Germany training samples, encoder/BatchNorm freezing, exact model reload, padding-safe pooling, ranking gradients, source-road-balanced sampling, source matching independent of labels, ambiguity/traversal rejection and Bash syntax. These checks do not establish GPU success or improved test precision. Report actual results, including failure to improve if that occurs, then freeze Brazil outside future fitting and selection.
