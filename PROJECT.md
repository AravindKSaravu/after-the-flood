# After the Flood — AI agent project context

Last reconciled: **21 November 2026**. This is the primary handoff for a fresh AI agent. It describes the current implementation, completed experiments, limitations and next actions without requiring the conversation history. Read the linked primary artifacts before changing scientific code or claiming a result.

## 1. Purpose and research question

Help a flood-response mapping analyst prioritize known roads for inspection using disaster imagery. The original question is: **with a budget of 20 checks, which ranking finds the most flood-labelled roads?** Later experiments examine geographic transfer, distinct-road shortlists, road-focused supervision and road-pixel inundation segmentation.

The deep-learning research investigates whether pretrained visual encoders, before/after features, road geometry, multi-event supervision and fine-tuning improve this prioritization on genuinely unseen events. It measures how those improvements transfer and where they fail.

This project does not compute the fastest rescue route, measure lives saved, establish road passability, or authorize a vehicle to cross water. The demo is an analyst inspection aid using historical imagery. Do not describe it as an operational emergency system or promise error-free predictions.

## 2. Current state — read this before taking action

| Item | Actual state |
| --- | --- |
| Historical ranking experiments | Completed, audited and frozen; see the results table below. |
| Francine road-pixel experiment and error audit | Completed and frozen. Transfer performance is poor. |
| Latest AI-assisted development review | Complete decisions for 65 training and 17 validation candidates. Locked AI-v3 retains sparse support in 21 training images and five weak validation images. |
| Prospective Greece/Daniel 2023 test | 15 candidates reserved; not independently road-labelled. No model-developer visual inspection or test inference. |
| New independently verified aerial test event | **Not secured.** The source search is documented; do not claim otherwise. |
| New Rutgers GPU study | Training-only package prepared and locally verified, **not submitted or scientifically trained**. Go/no-go decision (21 Nov 2026): **no-go** for the registered 12-run comparison; package stays frozen. See [ROBUST_GO_NO_GO.md](ROBUST_GO_NO_GO.md). |
| Current model improvement claim | Germany test only: foundation-model features (job 1367603) raise AP 0.674 → 0.759 (validation-selected, borderline) / 0.786 (selection-free ensemble, CI excludes 0); 17/20 vs 15/20. Not re-tested on new events. AI-label preparation: none. |
| Historical integrity | 8,231 protected result/checkpoint files matched the current reference at the latest milestone. |

**Current goal (user, 21 Nov 2026):** this is a final deep-learning course project. The bar is a good class presentation: **max 3 slides, 3 minutes**; graded 25 pts by the instructor + 25 pts by an LLM rubric (demo/visualization 10, LLM/GenAI/DL techniques 15, +5 VC/NeurIPS bonus; prompt injection = 0), not solving operational flood response. **Verdict: the existing frozen results are sufficient; stop searching for new data; no new GPU training is required for the presentation.** Story, headline numbers and slide outline: [PRESENTATION_STORY.md](PRESENTATION_STORY.md). **The 3-slide deck is built** ([presentation/README.md](presentation/README.md); live, private artifact https://claude.ai/artifact/WfNv7rSsKtibeBLGgLVadk) with speaker scripts; the presentation is on Wednesday 25 Nov 2026. The presentation was given and went well. **Final report (due 7 Dec 2026, Canvas):** `presentation/report/Final_Report.docx` / `.pdf`, built by `presentation/report/build_report.py` from `report_content.py`; figures from `make_figures.py` (numbers copied from frozen result files).

Research-only note (not needed for the course): the immediate scientific bottleneck is independently verified, acquisition-matched road truth for a new aerial event. The five-image AI validation set is too small and shares annotation bias. More GPU time or a larger encoder alone is not established as the solution.

Current detailed handoff: [ROBUST_GPU_PREPARATION.md](ROBUST_GPU_PREPARATION.md). Go/no-go decision and re-entry criteria: [ROBUST_GO_NO_GO.md](ROBUST_GO_NO_GO.md) (evidence: `robust_go_no_go.py` -> `results/robust_roads/go_no_go/evidence.json`). Source-search status: [NEW_AERIAL_TEST_SEARCH.md](NEW_AERIAL_TEST_SEARCH.md).

## 3. Workspace, repository and execution environment

- Actual project root: `C:/Users/aravi/OneDrive/Documents/Computer Science/Deep Learning/FP`. The chat's current working directory can be elsewhere; set the project working directory explicitly.
- Git repository: `https://github.com/AravindKSaravu/after-the-flood` (private). Current branch at this handoff: `main`. Existing user authorization to save work to this repository persists; inspect Git status and preserve unrelated changes.
- Last implementation milestone: commit `7025ae0` (conservative AI labels and isolated Rutgers preparation). Later documentation commits may follow; use `git log` for the exact current revision.
- Local shell: PowerShell. Python executable: `.venv/Scripts/python.exe`; Python 3.13. Local CPU PyTorch 2.10.0 / torchvision 0.25.0.
- Rutgers host: `ilab1.cs.rutgers.edu`; account `aks291`. Existing project volume: `/common/users/aks291/after-the-flood`.
- Saved Rutgers runtime evidence: PyTorch 2.13.0+cu126 / torchvision 0.28.0+cu126; previous jobs used NVIDIA RTX A4500 GPUs, about 19 GB usable memory. Current availability must be checked through Slurm.
- Heavy work belongs in a GPU/CPU Slurm allocation, not the login node. Interactive Rutgers authentication has been necessary. Never request passwords/codes in chat or store them in project files; use the launcher's hidden terminal prompt.
- Core pinned dependencies: [requirements.txt](requirements.txt). CPU torch/torchvision setup is in [README.md](README.md). Optional figures/source inspection: [requirements-analysis.txt](requirements-analysis.txt). Rutgers launchers additionally use `paramiko` in the existing local environment.

`data/`, `work/`, `.venv/`, bulk predictions and most generated demo assets are excluded from Git. A clone contains code, protocols, hashes, reports and selected evidence, **not all raw data or model binaries**. Some old source caches exist only on Rutgers. Never interpret a missing local cache as an incomplete or failed historical experiment.

## 4. Architecture and code map

### Original SpaceNet road-ranking pipeline

```text
SpaceNet RGB + known road geometry + source flood annotations
  -> fixed geographic split and duplicate/identity checks
  -> post-event raster aligned to the before-event geographic grid
  -> paired 128-pixel road crops
  -> ImageNet MobileNetV3-Small visual features
  -> pooled road representations / train-only PCA / logistic head
  -> ranked candidate queue -> first 20 -> offline map and image evidence
```

- [fetch.py](fetch.py): verified original Germany archive download.
- [dataset.py](dataset.py): official mappings/labels, alignment, split, duplicate checks and crop manifests.
- [benchmark.py](benchmark.py): image-change baseline; frozen MobileNetV3-Small features (576 channels), crop averaging, train-only 64-component PCA and standardized logistic heads. Validation AP selects regularization. The original models use deep features plus a shallow fitted classifier; they are not end-to-end fine-tuned segmentation models.
- [road_features.py](road_features.py), [followup.py](followup.py): revised paired features retain post-event information, use road-focused temporal context, mask suspected black fill and approximate common native resolution.
- [run.py](run.py): original stage CLI. [export_demo.py](export_demo.py): standalone saved-result inspection app in `results/demo/index.html`.
- Original post-event model consumes after imagery. Original/revised paired models use both dates. No paired transfer is claimed where a matching before image was unavailable.

### GPU fine-tuning and road-focused ranking

- [finetune.py](finetune.py): neural fine-tuning/frozen-encoder controls; original Germany development split.
- [prepare_floodnet.py](prepare_floodnet.py), [rutgers_repeat.py](rutgers_repeat.py): auxiliary FloodNet road patches and seed/control experiments.
- `multievent_data.py`, `multievent_train.py`, `multievent_evaluate.py`: multi-event road-focused/global comparison. Geometry-only masks pool encoder features; they contain no flood labels. A global context branch remains, so road focus does not eliminate contextual shortcuts.
- `expanded_events.py`, `extent_roads.py`, `rutgers_expansion.py`: expanded event development, reviewed-extent exposure sources and event-balanced validation.
- `distinct_*.py`, `rutgers_distinct.py`: source-road bags, mean/top-two crop pooling, BCE/ranking alternatives and one checked location per source road.
- `valencia_test.py`, `independent_idalia.py`, `louisiana_test.py` and matching `analyze_*.py`: historical external evaluations and audits. These are completed studies, not current launch instructions.

### Dense road-pixel segmentation

- `matched_*.py`, `rutgers_matched.py`, [MATCHED_ROADS_RESULTS.md](MATCHED_ROADS_RESULTS.md): frozen Francine experiment. RGB-only MobileNetV3-Small decoder combines 24/48/576-channel features at stride eight, upsamples logits and scores only labelled road pixels. Tuned models update the last three encoder blocks; frozen controls do not. BatchNorm statistics stay frozen.
- [robust_model.py](robust_model.py): new matched families: MobileNet dense reference, MobileNet U-shaped skip decoder, ResNet-34 skip decoder, EfficientNet-B0 skip decoder. The three new skip decoders use stride-four fine features and common decoder widths. All new arms update the encoder with frozen BatchNorm statistics.
- Ground-truth masks supervise loss or score predictions. They never enter the RGB segmentation model's forward pass. Geometry masks in older ranking models are separate, label-independent inputs.

## 5. Datasets, units and leakage rules

Original Germany retained split: **385 train roads / 207 validation roads / 233 test roads**, with **95 / 43 / 84 flooded**. West/central/east longitude bands are frozen; boundary tiles, crossing source identities and conflicting duplicates were excluded. Do not redraw the split to improve results.

Louisiana East has 2,704 eligible roads, 558 labelled flooded. It was external evaluation data, never new training data. Entire previously evaluated events stay out of future fitting/model selection even when another download uses a different filename, site, dataset or official train folder.

Label standards differ:

| Source | What its labels describe |
| --- | --- |
| SpaceNet 8 | Flood status of supplied road annotations; source geometry is not automatically a unique physical road. |
| CRASAR | Reviewed road conditions/corridors, with alignment adjustments; an affected segment can include visibly unflooded portions. |
| FloodNet | Acquisition-specific aerial semantic labels, including flooded/non-flooded roads; Harvey is already used. |
| Jiujiang | Acquisition-specific road/flooded-road masks; already used for training. Independent expert-review strength is not assumed. |
| DeepFlood/CEMS intersections | Explicitly extent-derived road exposure proxies, not direct pavement or passability truth. |
| FWISD | Francine road-pixel annotations with the publisher's review procedure; now a frozen test. |
| AIFloodSense AI-v3 | AI-interpreted sparse road interiors restricted to agreement with publisher water/background masks; weak labels, not independently verified road truth. |

Do not move Laura into training because an older `work/multievent` cache says `split=train`: the later matched pixel protocol reserves Laura for validation. Source roles in the current protocol take precedence over obsolete cache labels. Keep related Trami/Kristine frames together; related Daniel-region 2023 sources are embargoed. Training seeds reuse geography and are not independent event replications.

## 6. Completed results and their meaning

The following summarizes saved results; consult each report/JSON for precise target and candidate rules. Never fit or select a new winner using these test scores.

| Study | Main saved finding | Interpretation / report |
| --- | --- | --- |
| Germany east, 233 roads / 84 flooded | Image change 4/20; original post-event 15/20; original paired 10/20 | Original paired underperformed. [OVERVIEW.md](OVERVIEW.md), `results/metrics.json`. |
| Revised paired, Germany validation | Revised paired 13/20 vs original post-event 12/20 | Development selection, not a revised Germany test score. [FOLLOWUP.md](FOLLOWUP.md). |
| Louisiana East, 2,704 / 558 | Original post-event 11/20; revised paired 12/20 | One-road external gain, not broad reliability. `results/louisiana/metrics.json`. |
| Germany GPU controls | Post-event seeds 14/15/15; matched frozen controls same counts | No added hits attributable to encoder updates in that matched control. [DATA_EXPERIMENTS.md](DATA_EXPERIMENTS.md). |
| FloodNet-assisted Germany validation | 17/16/16, mean P20 81.7% | The often-mentioned 80–85% is development performance. [FLOODNET_REPEATS.md](FLOODNET_REPEATS.md). |
| Idalia external, 321 / 37 | FloodNet seeds 0/3/2 in 20, mean P20 8.3% | Development precision did not transfer. [INDEPENDENT_IDALIA.md](INDEPENDENT_IDALIA.md). |
| Michael external, 282 / 6 | Road-focused seeds 3/3/2 vs global 1/0/1 | Mean P20 13.3% vs 3.3%; maximum possible P20 is 30%. [MULTIEVENT_RESULTS.md](MULTIEVENT_RESULTS.md). |
| Florence, 66 / 65 | Every compared model 20/20 | Almost all candidates positive; cannot identify a best model. [EVENT_EXPANSION_RESULTS.md](EVENT_EXPANSION_RESULTS.md). |
| Valencia, 3,966 locations / 61 positive | Focused segment P20 91.7%; distinct-source-road P20 68.3%; matched distinct global 55.0% | Correlated segments inflate segment-level interpretation; use the distinct-road number for the distinct-road question. [VALENCIA_RESULTS.md](VALENCIA_RESULTS.md). |
| Brazil, 2,747 locations / 1,471 source ways | Validation-selected top2 BCE seeds 1/1/2 in 20: mean 6.7%, below the capped random reference 10.8% | Acquisition/target mismatch and model failure remain. [DISTINCT_ROADS_RESULTS.md](DISTINCT_ROADS_RESULTS.md), [BRAZIL_AUDIT.md](BRAZIL_AUDIT.md). |
| Germany test, VLM foundation models (job 1367532) | CLIP/SigLIP zero-shot 10/11 in 20 with no labels; linear probes 15/16 (AP 0.65/0.71) vs MobileNet 15 (AP 0.67) | Zero-shot beats change baseline/random; probes tie the CNN (bootstrap CIs include 0). [VLM_RESULTS.md](VLM_RESULTS.md). |
| Germany test, extended foundation comparison (job 1367603; 67 registered variants) | Validation-selected RemoteCLIP B/32 probe 17/20, AP 0.759 (+0.085, CI −0.005..+0.175); selection-free 8-encoder rank ensemble 17/20, AP 0.786 (+0.112, CI +0.040..+0.175); CLIP L/14 zero-shot 16/20 | Foundation features beat the ImageNet CNN; about 6× more label-efficient; before+after hurt every encoder. [FOUNDATION_RESULTS.md](FOUNDATION_RESULTS.md). |
| Transfer of foundation probes (job 1368460), Idalia / Valencia | Germany-val-selected RemoteCLIP probe 11/20 / 1/20; 8-encoder ensemble 0/20 / 6/20; zero-shot (Germany-val-chosen) 15/20 / 0/20; original 3/20 / 2/20 | Trained heads transfer inconsistently; zero-shot excels where labels match visible water (Idalia) and fails on extent-proxy labels (Valencia). [TRANSFER_RESULTS.md](TRANSFER_RESULTS.md). |
| Francine, 3,750 images | Frozen: P24.5%, R10.7%, IoU7.8%; tuned: P30.8%, R9.3%, IoU7.5% (three-seed means) | Precision improvement came with worse recall/IoU; no reliable transfer established. [MATCHED_ROADS_RESULTS.md](MATCHED_ROADS_RESULTS.md). |

Metric definitions:

- `precision@20 = flooded items in the first 20 / 20`; count the exact selected location's label, not some other flooded portion of its source road.
- `recall@20 = flooded items found / all eligible positive items` under the stated unit.
- Ranking AP summarizes the entire ranked list. It is not thresholded classification accuracy.
- Pixel precision `TP/(TP+FP)`, recall `TP/(TP+FN)`, IoU `TP/(TP+FP+FN)` apply only to reviewed road-pixel support. Unknown pixels contribute to none of these counts.
- Loss is a training objective; lower loss does not prove geographic transfer or better recall. Overall accuracy is dominated by clear pixels in imbalanced data.
- On Francine, always predicting clear gives about 93.5% accuracy while detecting no flooded pixels. Never use that as evidence of a useful detector.
- Do not directly compare pixel precision with precision at 20 roads, or source-road results with correlated segment results. Do not call a ranking score a calibrated probability.

## 7. What the error audits established

### Paired images

Whole-crop temporal embeddings can be distracted by illumination, blur, fill pixels and mismatched image detail. Road-local features, retaining a post-event branch and approximate resolution matching helped some Louisiana examples. These are observations/hypotheses, not proof of a single causal failure. Revised paired Germany-test performance was not retrospectively substituted for the original score.

### Brazil

The road/crop exports reproduced from source rasters and the CRS/alignment checks did not reveal a uniform coordinate-system mistake. The mapped exposure time is **8h36m later** than the RGB acquisition and is model-assisted. Some labelled-positive roads show exposed pavement; some visible inundation is ranked poorly. Do not quantify the fraction of failure caused by data versus model, relabel Brazil, reverse scores or tune an alignment shift using this test. [BRAZIL_AUDIT.md](BRAZIL_AUDIT.md).

### Francine

About **84.8%** of labelled flooded-road pixels are missed by all three tuned seeds, and about **74%** of positives have scores below 0.05 on average. Interior/seam analyses show this is not chiefly a boundary-only error. Training-positive diversity was narrow despite thousands of crops: Harvey positives came from one orthomosaic; Jiujiang positives from 26 filename groups. Dark/obscured road corridors, water appearance and target-semantic differences need development review. Visual disagreement does not prove the test labels wrong. [FRANCINE_AUDIT.md](FRANCINE_AUDIT.md).

Current direction: improve source/target quality and event diversity, preserve uncertainty, use stronger event-separated validation and bounded matched model comparisons. Do not assume more epochs or compute solves these problems.

## 8. Latest AI label version and training package

AIFloodSense version 1 contains 470 images, but **not 470 verified road-label training examples**. Archive SHA256: `36d526330d4c9bad9fb1f5d556e0d53a854626719300cd0b3be97976602fc172`. Source inventory/role locks are under `results/robust_roads/`. Publisher README and Kaggle licence fields differ (CC-BY vs CC-BY-NC); retain the discrepancy and research/noncommercial restrictions.

Registered candidates: training California2023 38, Maiduguri2024 10, Trami/Kristine2024 17; validation Italy2023 11 and Slovenia2023 6; prospective Greece/Daniel2023 test 15. Publisher folder names do not define project roles.

| AI-v3 role / event | Retained images | Flooded pixels | Clear pixels |
| --- | ---: | ---: | ---: |
| Train California | 18 | 165,520 | 15,104 |
| Train Trami/Kristine | 2 | 2,000 | 1,475 |
| Train Maiduguri | 1 | 3,855 | 0 |
| Validation Italy | 3 | 560 | 1,312 |
| Validation Slovenia | 2 | 2,040 | 850 |

- AI-v2 records the first complete 25/5 support proposal. QA removed vegetation/sign supports in 218/223/233, added unknown occlusion polygons and rejected publisher-water disagreements, including the clear proposal in 376. AI-v3 is the current conservative version; earlier drafts and locks remain intact.
- Sparse interiors are labelled; all other/uncertain pixels remain 255. AI flooded support requires publisher mask255 agreement; AI clear support requires publisher background0 agreement. Mask85(building)/170(sky) and disagreements are ignored. These checks do not make the AI road identity correct or provide independent expert verification.
- Current new trainer uses **only the 21 AI-v3 training images**, not automatic concatenation with the older 4,863-crop corpus. It initializes encoders from ImageNet; it does not warm-start old road checkpoints. It is a small exploratory study, not a larger verified supervised dataset.
- Four families × seeds2026/2027/2028 = 12 planned runs. Native512 crops, batch4, 32steps/epoch, max30epochs, patience6, masked per-image BCE+0.5Dice, AdamW encoder1e-5/decoder1e-4, warm-up/cosine, gradient clipping, frozen BatchNorm. Event/class-attempt sampling falls back to available positives when a selected event has no clear support; record that confounding.
- Native validation tiles overlap with mean-logit aggregation. Epoch/family selection uses weak-validation macro event IoU at0.5. A validation-only threshold grid considers F1 and recall constraints; no qualifying point means descriptive0.5. This five-image selection cannot establish an operational winner.
- GPU preparation namespaces `results/robust_roads/gpu/` (superseded unsubmitted version) and **`gpu_v2/` (current)** differ from AI label versions `ai_v2/ai_v3/`. Do not confuse their version numbers.
- Current package: `work/robust_roads/robust-gpu-upload.tar.gz`, **3,489,579bytes**, SHA256 `e35822efe4619ea4e93facdf84784bfa1bcabbf05a0388d52f2e87e4ba0ffe8f`. 71 files; no held-out RGB or test target included.
- Remote submission isolates code/data beneath `/common/users/aks291/after-the-flood/experiments/robust-ai-<protocol-hash>`. It does not extract into the old project root. Epoch-boundary recovery saves optimizer/scheduler/scaler/RNG states; finished runs are hash-checked and not retrained.
- Synthetic CPU checks passed all four train/validation/reload paths, exact interrupted/resumed CPU weights, zero ignored-pixel gradient, native coverage/counts, scheduler parsing, path guards and isolated archive import. **CUDA fitting is not locally verified.** The allocated-GPU preflight checks actual512 crops/batch4 and the registered torch/torchvision pair before fitting.

Main files: `robust_sources.py`, `robust_ai_review.py` (initial drafts), `robust_ai_labels_v2.py`, `robust_ai_labels_v3.py`, `robust_model.py`, `robust_gpu_train.py`, `robust_gpu_runtime.py`, `robust_gpu_ilab.sbatch`, `rutgers_robust.py`.

## 9. Independent-test qualification and review interfaces

Current `results/robust_roads/new_test_qualification.json` has `qualified_event=null`, `test_inference_allowed=false`. Checked sources either lack direct road truth, concern already used events, are inaccessible, or use the user-rejected ground-camera viewpoint. Do not repeat an unqualified candidate as a confirmed dataset discovery.

A blind independent-annotation packet is ready: `work/robust_roads/independent-review/Greece-Daniel-2023-blind-road-review.zip` (1,703,887bytes, SHA256 `43b4c921bd237a12acc35a76a5efabf3f6ee9ff77dd9cc25cfdab9f080ed08f1`). It contains15 pinned original acquisitions, publisher masks, metadata and instructions; **no road truth, AI test-road labels or predictions**. No independent reviewer is assigned and no external message was sent. Downloading/packaging test bytes is not visual model development; do not claim the bytes were never accessed.

`road_label_review.py` serves the human annotation app at localhost8766. It preserves native coordinates, unknown pixels, decision history and an immutable human-review gate. Its eight initial AI drafts are not the latest AI-v3 dataset. `robust_labels.py` is the human-only exporter; do not weaken it or sign AI decisions as human review. The synthetic8767 demo has separate storage and must never become training data. Check server availability; old process/session IDs are not durable across chats.

The user cannot confidently adjudicate roads and explicitly requested AI assistance. **Do not assign annotation back to them or ask them to certify labels they cannot assess.** An independent qualified reviewer or another verified aerial source is needed for a strong test. Do not contact third parties without authorization.

## 10. Frozen evaluations and authoritative artifacts

Never overwrite or rerun completed inference in its published namespace. Preserve old labels, split IDs, candidate eligibility, preprocessing, selected checkpoints, thresholds, predictions and metrics. Use audits with saved predictions; new experiments need separate versioned namespaces. Former test events cannot become development data.

| Area | Authoritative artifacts |
| --- | --- |
| Broad historical protection | `results/robust_roads/historical_reference.json` (8,231files, including 37 historical checkpoints) |
| Germany / Louisiana | `results/metrics.json`, `results/split.json`, `results/louisiana/metrics.json`, associated protocols/predictions and audit references |
| Idalia / Michael / Florence | `results/independent_idalia/`; `results/multievent/heldout/`; `results/event_expansion/heldout/` |
| Valencia / Brazil | `results/valencia/protocol_lock.json`, `prepared_lock.json`, `verification.json`; `results/distinct_roads/heldout/published_lock.json`; `results/brazil_audit/verification.json` |
| Francine / audit | `results/matched_roads/heldout/published_lock.json`, `independent_verification.json`; `results/francine_audit/` |
| New weak labels | `results/robust_roads/ai_v3/labels_lock.json`, `summary.json`, `verification.json`; raw targets/manifests in `work/robust_roads/ai_v3/` |
| New prepared GPU study | `results/robust_roads/gpu_v2/protocol.json`, `protocol_lock.json`, `package.json`, `archive_verification.json` |
| Go/no-go evidence (no training) | `results/robust_roads/go_no_go/evidence.json` |
| Test not yet qualified | `results/robust_roads/new_test_qualification.json`, `independent_review_packet.json` |

Treat protocol/lock/source bytes and audited numerical artifacts as the authority for their experiment. A report or old prose claim does not override them. Administrative remote artifact exceptions are explicitly coded; never apply them to scientific labels/checkpoints. `.gitattributes` preserves frozen/source bytes across platforms: do not casually normalize line endings, regenerate JSON or bulk-format hashed code.

## 11. Safe startup and useful commands

From the actual project root in PowerShell:

```powershell
# Inspect state; no training or held-out inference.
git status --short
.\.venv\Scripts\python.exe robust_sources.py verify

# Reuse/verify the currently prepared training-only package; no login/submission.
.\.venv\Scripts\python.exe rutgers_robust.py --prepare

# Optional: start the annotation interface; not a training launcher.
.\.venv\Scripts\python.exe road_label_review.py
```

- Read `work/robust_roads/gpu-submission.json` **if it exists** before any launch. Work status is more current than the prepared package's `submitted=false` field. Default preparation does not contact Rutgers. Explicit `--submit`, `--resume`, `--retry-failed` modes are documented in [ROBUST_GPU_PREPARATION.md](ROBUST_GPU_PREPARATION.md). A disconnected monitor does not mean Slurm stopped; recover existing IDs before considering resubmission.
- `check_robust_models.py`, `check_robust_training.py`, `check_robust_package.py`, `check_robust_review.py` cover different software paths. Rerun checks relevant to a change, not every expensive historical experiment. Synthetic checks must remain visibly distinct from scientific training.
- **Do not run `run.py all` or `run.py evaluate` against the existing results folder.** They are original reproduction commands and can overwrite frozen outputs. A genuinely new run requires isolated work/output locations and an explicit protocol.
- Existing demo: open `results/demo/index.html` if the ignored export exists, or serve that directory locally. It is an offline saved-ranking/map/evidence demo, not the new pixel model or a live Rutgers monitor. Regenerating the original export also writes evidence; do not do it casually inside frozen namespaces.
- VLM foundation-model comparison **completed**: iLab job **1367532** in `/common/users/aks291/after-the-flood/experiments/vlm-probe-data-ddfee60ff27b`; results downloaded to `results/vlm_probe/` (frozen; script refuses overwrite). Earlier jobs 1367472/1367491/1367503/1367514/1367520 failed in setup before any test scoring. iLab notes: the shared interpreter is a venv (bridge its site-packages with a .pth), node /tmp has a ~2 GB per-user quota, and open_clip 2.32 needs transformers<5.
- Do not assume an old job is still active. Completed known jobs include1357150(multi-event),1358081/1358082(expansion),1362431/1362432/1362433(distinct),1364922/1364923/1365975(matched Francine). Verify relevant live status through the proper launcher/Slurm when needed; never resume one to launch a different experiment.

## 12. Next actions and user constraints

0. **Course priority:** build the presentation from [PRESENTATION_STORY.md](PRESENTATION_STORY.md). Items 2–5 below are optional research extensions, not course requirements.
1. Check current files/status against this handoff. Preserve all historical hashes and the AI-v3/protocol locks.
2. Secure independent acquisition-matched aerial road labels on a genuinely new event. The reserved Greece packet is a possible reviewer handoff, not qualified truth. Record review provenance, uncertainty, event independence, positive/clear support and exclusions before scoring. The source may fail feasibility; do not invent roads to pass a gate.
3. **Decided: no-go** for the sparse AI-only study as registered ([ROBUST_GO_NO_GO.md](ROBUST_GO_NO_GO.md)). Every validation image is single-class (2 flooded / 3 clear regions), so whole-image guessing reaches macro IoU 1.0 and predicting all-flooded reaches 0.50. Next: build a successor development set meeting criteria A–C there (≥3 events, ≥30 flooded and ≥30 clear regions, mixed-class images, independent labels), or register a legacy+AI-v3 arm with a role/target-semantic audit, then a new `gpu_v3/` protocol. Keep `gpu_v2/` frozen.
4. Only if the no-go is explicitly overridden or its criteria are met: to execute the prepared exploratory study, use the isolated launcher and interactive Rutgers login, run the GPU preflight, record job IDs and monitor/recover existing jobs. No new run has happened as of this handoff.
5. Freeze all new selections/checkpoints/thresholds before a separately qualified test stage; independently audit its counts and then freeze that new evaluation. Do not select a winner or fix labels from its outcomes.
6. Present precision and recall/IoU or AP together with support counts, event variability, false alarms, misses and runtime. Do not use one favorable metric or the81.7% development result as a universal accuracy claim.

Persistent user preferences: build in the existing FP folder; continue useful authorized work without repeated permission questions; preserve every evaluation; use honest label provenance and unknown support; provide clear evidence and GitHub visibility; **do not create a PowerPoint** unless the user changes that request. No claim of perfection, operational safety or lives saved is justified.

## 13. Handoff maintenance

At each milestone, update this file's **current state**, architecture/data changes, verified findings, concrete next actions and unresolved requirements. Replace stale current-state claims rather than appending contradictory status paragraphs. Keep preparation, scientific execution and completed evaluation clearly distinguished. Record source/protocol hashes and job IDs when relevant; never record credentials.

[PROJECT_HISTORY.md](PROJECT_HISTORY.md) preserves the full previous chronological handoff verbatim. It contains superseded plans and permissions/status statements; **it is historical context, not the current task instruction or current execution state**. Consult it for detailed recovery history after reading this file. This consolidated context and the primary artifacts should be sufficient to start a fresh AI session.
