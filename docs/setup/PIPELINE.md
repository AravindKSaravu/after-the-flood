# Original Germany pipeline: setup, data rules and outputs

This is the detailed technical reference for the original SpaceNet 8 pipeline and the early follow-up studies. It used to be the body of the README. For the project overview, results and repo map, see [README.md](../../README.md).

> **Warning:** `run.py all` and `run.py evaluate` regenerate the original outputs. Never run them against the existing `results/` folder; use fresh `--work` and `--output` directories. Completed evaluations are frozen.

## Run on Windows

From this folder with Python 3.13:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python fetch.py
.\.venv\Scripts\python run.py all --threads 4
```

The first download is 1,357,293,885 bytes. Extraction requires about 1.83 GB. Allow additional room for the environment, crop cache, and generated evidence. The encoder weights download on the first evaluation. Set `--data`, `--work`, and `--output` to put the extracted dataset, cache, or results on another drive. `fetch.py` also accepts `--archive`.

Run stages individually with `run.py overlays`, `run.py prepare`, `run.py evaluate`, or `run.py demo`. `prepare` writes the split before any crops. `evaluate` reuses embeddings tied to the manifest and encoder. Use a fresh work directory for an independent run or after changing preprocessing. The generated demo opens directly from `results/demo/index.html`. Keep that folder together when copying it. It runs with JavaScript enabled and requires no network or Python process.

## Dataset and split

- Inputs are the public `Germany_Training_Public` archive and its image-to-label mapping. Prefer the first official post-event slot and use the second only when the first is blank. Read RGB channels and warp the chosen post-event raster to the exact pre-event transform, dimensions, and CRS with bilinear resampling.
- Follow official road selection and labeling where applicable. A road record has a highway attribute and non-null lanes. `"yes"`, numeric 1, and true map to flooded. Other values, including null, map to unflooded. The manifest flags values outside the expected set and records other exclusions. The eligible geometry is a LineString or MultiLineString with a source ID.
- Fixed longitude bands define west/train, central/validation, and east/test. The two cuts are at 46% and 74% of the mapped longitude extent. Drop tiles that straddle a cut. Check pre-grid footprint overlaps and exclude all otherwise eligible pieces of a source road if it appears in more than one retained split. Remove nearly coincident copies by a symmetric metric-geometry overlap test and exclude conflicting duplicate labels. Adjacent, geometrically distinct annotated pieces can remain separate segments of a single source way in the same split.
- Sample a 128 × 128 native pre-grid window at the midpoint of each at-most-25 m interval along the road. Shift windows inward at tile edges. Require 85% shared valid pixels and at least 25 valid corridor pixels. Fill jointly invalid pixels with gray in both images. Segments without valid crops are excluded from all methods.

## Comparison

Image change computes mean absolute RGB change per pixel in the 4 m road corridor, then takes the 90th percentile per crop and the mean across crops. Select raw change or change with a local median RGB offset removed by validation average precision.

Both neural methods use a frozen ImageNet MobileNetV3-Small encoder at 128 × 128 with ImageNet RGB normalization. Mean-pool crop embeddings per road and date. The post-event model uses the after embedding. The paired model concatenates before, after, and signed after-minus-before. Both use 64 PCA components, feature standardization, and an equally sized L2 logistic head. Fit PCA and scaling on train only and select the regularization parameter by validation average precision.

Rank raw scores in descending order, breaking ties by segment ID. Report flooded found, precision, and recall at 20 per held-out area and average precision for the full held-out candidate set. Raw classifier margins and change scores are method-specific ranking values.

## Outputs

| Output | Contents |
| --- | --- |
| `results/overlays/` | One flooded and one unflooded development example with original road, tile, and image IDs |
| `results/split.json` | Geographic cuts, tile assignment, and overlapping footprint pairs |
| `results/manifest.jsonl` | Source IDs, files, geometry, label, split, crop windows, and status per road record |
| `results/preprocessing.json` | Counts, exclusions, and preprocessing runtime |
| `results/metrics.json` | Held-out metrics, validation choices, and measured runtimes |
| `results/predictions.csv` | Shared held-out candidates with scores and ranks from all three methods |
| `results/evidence/` | Paired overlays for representative held-out cases |
| `results/demo/index.html` | Offline inspection map, shortlist, evidence, and optional benchmark labels |
| `work/` | Aligned crops, compact embedding cache, and fitted model heads |


## Paired-model follow-up

[Read the error audit and development comparison](../results/FOLLOWUP.md). After the original pipeline completes, run `python followup.py all --threads 4` using the project environment. The follow-up reads the frozen predictions for diagnosis, trains and selects variants using the existing training and validation areas, and writes separate outputs under `results/followup/`.


## Louisiana East external evaluation

Run the Germany pipeline and paired-model follow-up first to produce the two checkpoints. Then download the official Louisiana East archive and run the inference-only evaluation:

```powershell
.\.venv\Scripts\python -m pip install indexed_gzip==1.10.3
curl.exe -fL --retry 3 -C - -o data/Louisiana-East_Training_Public.tar.gz https://spacenet-dataset.s3.amazonaws.com/spacenet/SN8_floods/tarballs/Louisiana-East_Training_Public.tar.gz
.\.venv\Scripts\python louisiana_test.py --threads 4
```

Keep at least 450 MiB of free scratch space beyond the 3.34 GB archive. Indexed reads stage only one batch of TIFFs and crops at a time under `work/louisiana/`. Both models score the same unique eligible segments. Louisiana East is treated as one inspection area, with one top-20 list per model. The run saves a protocol, full predictions, both shortlists, and metrics in `results/louisiana/`. It records the archive, checkpoint, and original Germany result hashes.

## GPU results

[Read the Rutgers fine-tuning analysis](../results/GPU_RESULTS.md) for validation comparisons, learning curves, and the next controlled experiments. Reproduce the comparison after downloading the GPU run outputs with `python analyze_gpu.py --verify-checkpoints`.

[Repeat controls and additional labeled data](../results/DATA_EXPERIMENTS.md) documents the three-seed comparison and the completed FloodNet auxiliary-training experiment.

[Three-seed FloodNet replication](../results/FLOODNET_REPEATS.md) reports the completed 85%, 80%, and 80% validation runs and their matching baselines.

## Independent Idalia evaluation

[Read the independent Florida test](../results/INDEPENDENT_IDALIA.md). The three frozen FloodNet-assisted models found 0, 3, and 2 flooded roads in 20 checks on 321 previously unused Steinhatchee River roads after Hurricane Idalia. The 80–85% Germany validation range did not transfer. Ten post-event checkpoints were compared without fitting; all historical evaluations remain unchanged. The report includes the frozen protocol, crop evidence, full rankings, source attribution, verification, and reproduction commands.

## Multi-event road-focused experiment

[Read the completed multi-event results](../results/MULTIEVENT_RESULTS.md). Rutgers job 1357150 trained on Germany west plus Harvey and Laura, selected on Ian, and tested once on Michael. Road-focused seeds found 3/3/2 flooded roads in 20 checks, versus 1/0/1 for matched global controls; previous FloodNet seeds found none. Mean focused recall was 44.4% on the six flooded Michael roads. All historical and Michael evaluations remain frozen. [Protocol and training details](../protocols/MULTIEVENT_PLAN.md). Verify the saved comparison without rerunning training or inference using `python analyze_multievent.py --job 1357150 --verify-only`.

## Expanded validation and new events

[Expanded-event results](../results/EVENT_EXPANSION_RESULTS.md): jobs1358081/1358082 completed training on2,037 segments and expanded validation to17,364 segments with255 positive labels. All22 models found20/20 on Florence, but the test has65 positive candidates and only1negative; a random shortlist finds19.70 positives on average. This result does not establish a best architecture or general100% precision. Florence uses the reviewed extent-derived exposure standard and remains separate from direct road-annotation tests. All results are frozen. [Protocol and source details](../protocols/EVENT_EXPANSION_PLAN.md).

SpaceNet imagery and annotations are licensed CC BY-SA 4.0. [SpaceNet 8 data and license](https://www.spacenet.ai/sn8-challenge/) · [Official label preparation](https://github.com/SpaceNetChallenge/SpaceNet8/blob/30ca30c2530c6a234d040f60a99a7366ff62d756/baseline/data_prep/geojson_prep.py) · [Official image alignment](https://github.com/SpaceNetChallenge/SpaceNet8/blob/30ca30c2530c6a234d040f60a99a7366ff62d756/baseline/datasets/datasets.py)
