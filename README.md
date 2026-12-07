# After the Flood

**Which 20 roads should responders check first after a flood?** This project ranks every known road in a disaster area by how likely it is to be flooded, so that an analyst's first 20 checks find as many flooded roads as possible. It compares trained CNNs with frozen Vision Transformers and CLIP zero-shot prompts, then tests everything on disasters the models never saw.

Rutgers Deep Learning (Fall 2026) final project by Aravind Saravu.

| | |
| --- | --- |
| 📄 **Final report** | [report/Final_Report.pdf](report/Final_Report.pdf) |
| ▶️ **Live demo** | [Flood Road Triage](https://claude.ai/artifact/5CzfTd9MHRABcmedVuN4au): replays the saved model scores on Hurricane Idalia |
| 🖥️ **Slides** | [report/slides.png](report/slides.png) (3-slide class presentation) |

> This is an **inspection aid**: it suggests where a person should look. It does not decide whether a road is passable, plan routes or replace a human check.

## Headline results

**Held-out German region** (SpaceNet 8, 233 roads, 84 flooded; split by region so test roads come from a place never seen in training):

| Method | Flooded roads in first 20 checks | Average precision |
| --- | ---: | ---: |
| Random checking | 7.2 | 0.36 |
| Pixel-change rule (no learning) | 4 | 0.38 |
| CLIP ViT-B/32 zero-shot, **no labels** | 11 | 0.41 |
| MobileNetV3 CNN + logistic regression | 15 | 0.674 |
| **RemoteCLIP ViT + logistic regression** (chosen on validation) | **17** | **0.759** |
| Rank ensemble of 8 encoders (no selection) | 17 | 0.786 (gain over CNN: 95% CI +0.040 to +0.175) |

All six Vision Transformers scored 16–19, and they matched the CNN's full-data quality with about **64 labelled roads instead of 385**.

**Unseen disasters, no retraining:**

| Event (what "flooded" means) | Germany-trained CNN | Best other result |
| --- | ---: | --- |
| Hurricane Idalia 2023, drone (visible water, human labels) | 3 / 20 | **15 / 20** CLIP zero-shot (all 12 zero-shot variants: 12–20) |
| Hurricane Michael 2018, drone (6 flooded roads max) | 1 / 20 | **3, 3, 2** road-focused network vs 1, 0, 1 for its matched control |
| Valencia 2024, satellite (flood-extent map) | 2 / 20 | **18, 18, 19** road-focused network trained on 3 events with extent-style labels |

<p align="center"><img src="report/figures/fig5_transfer.png" width="680" alt="Germany-trained models on Hurricane Idalia and Valencia"></p>

**Key findings**
1. A better *pretrained* encoder helped more than fine-tuning. Fine-tuned and frozen-encoder CNNs tied on every seed (14.67 vs 14.67 validation hits).
2. A trained classifier learns the look of its training disaster. On a new disaster, a general text prompt can beat it.
3. What the labels mean matters as much as the network. Zero-shot wins when labels describe visible water and fails on flood-extent maps, unless training included that label type.
4. Pooling features under the known road geometry is a useful inductive bias: it beat an identical global control on every seed on Michael.

## Start here

| If you are… | Read / run |
| --- | --- |
| **Grading or skimming** | The [final report](report/Final_Report.pdf), then the [demo](https://claude.ai/artifact/5CzfTd9MHRABcmedVuN4au) |
| **Checking a specific result** | The result reports in the [documentation index](#documentation-index); every number traces to a JSON file under `results/` |
| **Reproducing figures from saved results** | `python report/make_figures.py` (reads frozen results only) |
| **Running the tests** | See [Tests and integrity checks](#tests-and-integrity-checks) |
| **Extending a model** | The [repo map](#repo-map) shows where each network and pipeline stage lives |

## How it works

```text
road geometry + post-flood image
  → ~7 crops of 128×128 px along each road
  → encoder: trained MobileNetV3 (Track A) or frozen ViT / CLIP (Track B)
  → one flood score per road (neural head, logistic regression, or CLIP text similarity)
  → sort all roads → inspect the first 20 → count flooded roads, compute AP
```

**Track A: trained CNNs on a Rutgers iLab GPU (37 checkpoints, 3 seeds each)**

| Design | What is new | Code |
| --- | --- | --- |
| A1 Fine-tuned post-event network | Last 3 MobileNetV3 blocks trained (681,633 / 964,001 params), BatchNorm frozen, matched frozen-encoder control | [finetune.py](finetune.py) |
| A2 Paired before/after | [after, before, after − before] features | [finetune.py](finetune.py) `--method paired` |
| A3 Auxiliary pre-training | 2 epochs on 6,492 FloodNet road patches, then Germany fine-tuning | [prepare_floodnet.py](prepare_floodnet.py), [finetune.py](finetune.py) `--aux-work` |
| A4 Road-focused network | Pools features under a road-geometry mask at two depths; global control uses an all-ones mask | [multievent_train.py](multievent_train.py) |
| A5 Road bags (multiple-instance) | Top-2 crop pooling + pairwise softplus ranking loss on hardest negatives | [distinct_train.py](distinct_train.py) |
| A6 Road-pixel segmentation | Multi-scale decoder (24/48/576 channels), BCE + 0.5 Dice on labelled road pixels only | [matched_model.py](matched_model.py), [matched_train.py](matched_train.py) |

**Track B: frozen foundation encoders.** MobileNetV3, CLIP ViT-B/32 and L/14, SigLIP B/16, RemoteCLIP B/32 and L/14, DINOv2 B/14, with PCA + logistic regression, SVM, MLP and rank ensembles, plus CLIP zero-shot from fixed prompt sets. Embeddings are computed on the GPU ([foundation_embed.py](foundation_embed.py)); all fitting and scoring happens locally ([foundation_analysis.py](foundation_analysis.py), [transfer_analysis.py](transfer_analysis.py)).

## Repo map

All scripts sit at the top level because they import each other by module name and are pinned by SHA-256 in the frozen result locks. Moving them would break both. This map groups them by role instead.

| Role | Files |
| --- | --- |
| **Data download & preparation** | [fetch.py](fetch.py), [dataset.py](dataset.py) (split, crops, duplicate checks), [road_features.py](road_features.py), [prepare_floodnet.py](prepare_floodnet.py), [fetch_idalia.py](fetch_idalia.py), `multievent_data.py`, `expanded_events.py`, `extent_roads.py`, `distinct_data.py`, `distinct_inventory.py`, `matched_data.py`, `matched_sources.py`, `matched_register.py`, `inventory_expansion.py`, `inspect_inundation_archive.py` |
| **Original pipeline (frozen CNN baseline)** | [run.py](run.py) (stage CLI), [benchmark.py](benchmark.py) (pixel-change rule, MobileNetV3 features, PCA + logistic head), [followup.py](followup.py), [export_demo.py](export_demo.py) |
| **Track A: trained networks** | [finetune.py](finetune.py) (A1–A3), [multievent_train.py](multievent_train.py) (A4), [distinct_train.py](distinct_train.py) (A5), [matched_model.py](matched_model.py) + [matched_train.py](matched_train.py) (A6), [robust_model.py](robust_model.py) + `robust_gpu_train.py` (U-Net decoders on MobileNetV3 / ResNet-34 / EfficientNet-B0; built and tested, not trained) |
| **Track B: foundation models** | [vlm_probe.py](vlm_probe.py), [foundation_embed.py](foundation_embed.py), [foundation_analysis.py](foundation_analysis.py), [transfer_embed.py](transfer_embed.py), [transfer_analysis.py](transfer_analysis.py) |
| **Evaluation on unseen events** | `louisiana_test.py`, `independent_idalia.py`, `multievent_evaluate.py`, `distinct_evaluate.py`, `matched_test.py`, [valencia_test.py](valencia_test.py) |
| **Analysis & audits** | `analyze_gpu.py`, `analyze_repeats.py`, `analyze_floodnet_seeds.py`, `analyze_idalia.py`, `analyze_multievent.py`, `analyze_distinct.py`, `analyze_matched.py`, `analyze_valencia.py`, `audit_brazil.py`, `verify_brazil_audit.py`, `francine_audit.py`, `robust_development_audit.py`, `robust_go_no_go.py` |
| **Rutgers iLab GPU launchers** | `rutgers_*.py` (upload code, submit the Slurm job, stream the log, download results; the password is typed into a hidden prompt and never stored), `*_ilab.sbatch` (Slurm job scripts), `*_runtime.py` (cluster environment helpers) |
| **Tests & checks** | `test_distinct.py`, `test_event_expansion.py`, `test_matched.py`, `test_multievent_recovery.py`, `check_robust_models.py`, `check_robust_training.py`, `check_robust_package.py`, `check_robust_review.py` |
| **Labelling tools** | [road_label_review.py](road_label_review.py) + `road_label_review.html` (local annotation app), `robust_labels.py`, `robust_ai_*.py`, `robust_sources.py`, `review_*.py`, `matched_review.py`, `matched_qa.py` |
| **Report** | [report/](report): report text, figure and build scripts, final PDF |
| **Demo** | [demo/](demo): interactive ranking demo and the script that builds it |
| **Saved results** | `results/` (metrics, predictions, protocols, locks, figures for every study). Raw data (`data/`), caches (`work/`) and model weights are not in Git |

## Tests and integrity checks

The evaluation rules are part of the code, not just the write-up:

- **Protocols before scores.** Each study writes its variant list and selection rule to a `protocol.json` before any test score exists, and the analysis scripts refuse to overwrite a frozen `metrics.json`.
- **Matched controls and seeds.** Every trained comparison has a control that differs in one thing (frozen encoder, or all-ones road mask) and runs three seeds (2026, 2027, 2028).
- **Reproduction checks.** New code must reproduce old results exactly before it reports anything new (e.g., original CNN 15/20, AP 0.674). Downloaded GPU checkpoints are reloaded on CPU and must reproduce the same top-20 lists.
- **Hash locks.** Over 8,000 earlier result and checkpoint files are checked against SHA-256 references so no evaluation is silently overwritten.

Run the synthetic model checks (CPU, no data needed, about 30 seconds):

```powershell
.\.venv\Scripts\python check_robust_models.py
```

This builds all four segmentation architectures (1.0M to 22.7M parameters), runs forward/backward/reload, confirms that ignored pixels get zero gradient, and confirms that the historical files are unchanged. The `test_*.py` scripts are pre-submission checks for each GPU study (gradients, masks, caches, geographic separation) and need the local data caches.

Rebuild the report figures from the saved results (works from a fresh clone):

```powershell
.\.venv\Scripts\python report\make_figures.py
```

Re-verify a finished GPU study against its frozen hashes (needs the downloaded checkpoints under `work/`, which are not in Git):

```powershell
.\.venv\Scripts\python analyze_multievent.py --job 1357150 --verify-only
```

## Setup

Python 3.13 on Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
```

GPU work ran on Rutgers iLab (NVIDIA RTX A4500, PyTorch 2.13 + CUDA 12.6). Cluster notes are in [ILAB.md](docs/setup/ILAB.md). The full raw-data pipeline (1.36 GB SpaceNet 8 download, split rules, crop sampling, outputs) is documented in [PIPELINE.md](docs/setup/PIPELINE.md).

> **Do not run `run.py all` or `run.py evaluate` against the existing `results/` folder.** They regenerate the original outputs. Use fresh `--work` / `--output` directories for any new run.

## Documentation index

**Results**
- [OVERVIEW.md](docs/results/OVERVIEW.md): original pipeline at a glance
- [FOUNDATION_RESULTS.md](docs/results/FOUNDATION_RESULTS.md) and [VLM_RESULTS.md](docs/results/VLM_RESULTS.md): ViT / CLIP comparison on Germany
- [TRANSFER_RESULTS.md](docs/results/TRANSFER_RESULTS.md): foundation models on Idalia and Valencia
- [GPU_RESULTS.md](docs/results/GPU_RESULTS.md), [DATA_EXPERIMENTS.md](docs/results/DATA_EXPERIMENTS.md), [FLOODNET_REPEATS.md](docs/results/FLOODNET_REPEATS.md): fine-tuning, controls, FloodNet
- [MULTIEVENT_RESULTS.md](docs/results/MULTIEVENT_RESULTS.md), [EVENT_EXPANSION_RESULTS.md](docs/results/EVENT_EXPANSION_RESULTS.md), [VALENCIA_RESULTS.md](docs/results/VALENCIA_RESULTS.md): road-focused training and new events
- [INDEPENDENT_IDALIA.md](docs/results/INDEPENDENT_IDALIA.md), [DISTINCT_ROADS_RESULTS.md](docs/results/DISTINCT_ROADS_RESULTS.md), [MATCHED_ROADS_RESULTS.md](docs/results/MATCHED_ROADS_RESULTS.md): Idalia, Brazil, Francine segmentation
- [FOLLOWUP.md](docs/results/FOLLOWUP.md): why the original paired model struggled

**Plans and protocols** (written before the corresponding test)
- [MULTIEVENT_PLAN.md](docs/protocols/MULTIEVENT_PLAN.md), [EVENT_EXPANSION_PLAN.md](docs/protocols/EVENT_EXPANSION_PLAN.md), [VALENCIA_TEST_PLAN.md](docs/protocols/VALENCIA_TEST_PLAN.md), [DISTINCT_ROADS_PLAN.md](docs/protocols/DISTINCT_ROADS_PLAN.md), [MATCHED_ROADS_PLAN.md](docs/protocols/MATCHED_ROADS_PLAN.md), [ROBUST_ROADS_PLAN.md](docs/protocols/ROBUST_ROADS_PLAN.md)

**Audits and decisions**
- [BRAZIL_AUDIT.md](docs/audits/BRAZIL_AUDIT.md), [FRANCINE_AUDIT.md](docs/audits/FRANCINE_AUDIT.md), [DISTINCT_ROADS_REVIEW.md](docs/audits/DISTINCT_ROADS_REVIEW.md), [ROBUST_GO_NO_GO.md](docs/audits/ROBUST_GO_NO_GO.md), [NEW_AERIAL_TEST_SEARCH.md](docs/audits/NEW_AERIAL_TEST_SEARCH.md)

**Labelling and GPU preparation**
- [ROAD_LABEL_REVIEW_GUIDE.md](docs/setup/ROAD_LABEL_REVIEW_GUIDE.md), [ROBUST_GPU_PREPARATION.md](docs/setup/ROBUST_GPU_PREPARATION.md), [ILAB.md](docs/setup/ILAB.md)

**Full pipeline reference**
- [PIPELINE.md](docs/setup/PIPELINE.md)

## Data and credits

SpaceNet 8 imagery and annotations (CC BY-SA 4.0); CRASAR-U-DROIDs drone imagery and road annotations (CC BY 4.0); FloodNet; Inundation2Depth (Zenodo 10.5281/zenodo.17308287); Copernicus EMS EMSR773; Maxar Open Data (CC BY-NC 4.0); OpenStreetMap contributors (ODbL). Raw data is not redistributed in this repository.

**AI use.** I used Claude Code throughout this project, alongside my own thinking: prompting and meta-prompting, generating ideas and deciding what to try next. It helped write and debug the code and draft documents. I learned every part of the work and can explain all of the results.
