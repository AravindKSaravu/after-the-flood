# After the Flood

Rank known road segments for verification using before-and-after SpaceNet 8 imagery. The experiment compares how many SpaceNet-labeled flooded segments three methods find in the first 20 checks in the same held-out area. The inspection map uses historical imagery and shows possible inundation for verification.

[Start with the project overview and results](OVERVIEW.md).

**For a fresh AI agent:** read [PROJECT.md](PROJECT.md). It provides the current architecture, data roles, results, limitations, frozen-evaluation rules, execution commands and next steps without needing the chat history. The previous timeline is preserved in [PROJECT_HISTORY.md](PROJECT_HISTORY.md).

The [acquisition-matched road-pixel experiment](MATCHED_ROADS_RESULTS.md) is complete and frozen. Across three seeds on new Hurricane Francine imagery, fine-tuning raised pixel precision from 24.5% to 30.8%, while recall fell from 10.7% to 9.3% and flooded-road IoU fell from 7.8% to 7.5%. This does not establish robust flood detection. These conditional road-pixel metrics have different units from precision at 20 distinct roads. All 4,400 earlier result/checkpoint hashes matched. [Comparison and limitations](results/matched_roads/review/README.md).

The [Francine error audit](FRANCINE_AUDIT.md) adds 14 saved-prediction examples, training-support counts and score/spatial diagnostics. It identifies narrow positive-event diversity, strong score-transfer failure and unresolved label/visibility disagreements. All evaluations remain frozen.

The [next aerial-study plan](ROBUST_ROADS_PLAN.md) registered 97 candidate images across six event groups and MobileNet/ResNet/EfficientNet comparisons. The [annotation handoff](ROAD_LABEL_REVIEW_GUIDE.md) distinguishes the initial AI drafts from independent human verification. All 8,231 protected historical files still match.

Latest: [AI label review and Rutgers preparation](ROBUST_GPU_PREPARATION.md) are complete for a training-only exploratory study:21usable training images and5weak validation images after conservative QA, with uncertain pixels ignored. The twelve-run GPU package is locally tested and unsubmitted. A [new independently road-labelled aerial test event remains unresolved](NEW_AERIAL_TEST_SEARCH.md); AI validation is not independent accuracy. Existing evaluations remain frozen.

## Latest independent event: Valencia

[Read the full new-event comparison](VALENCIA_RESULTS.md). All 22 saved post-event checkpoints scored 3,966 untouched Algemesí road segments, including 61 mapped flood exposures. Expanded road-focused seeds found 18/18/19 in 20 checks (91.7% mean), versus 17/18/16 for matched global controls (85.0%) and 10/10/9 for FloodNet-assisted models (48.3%). Restricting the queue to one checked segment per source road gives mean precisions of 68.3%, 55.0% and 26.7%. These are extent-derived exposure targets and correlated 100 m units on one event, not verified passability or universal accuracy.

The protocol, inputs and checkpoints were fixed before inference. All 4,008 earlier result hashes matched. [Protocol](VALENCIA_TEST_PLAN.md), [visual error review](results/valencia/review/README.md), and [comparison chart](results/valencia/comparison.png). Audit the completed study using local source/checkpoint caches with `python valencia_test.py audit`; do not rerun completed inference. Optional source-inspection/figure dependencies are in `requirements-analysis.txt`.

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

[Read the error audit and development comparison](FOLLOWUP.md). After the original pipeline completes, run `python followup.py all --threads 4` using the project environment. The follow-up reads the frozen predictions for diagnosis, trains and selects variants using the existing training and validation areas, and writes separate outputs under `results/followup/`.


## Louisiana East external evaluation

Run the Germany pipeline and paired-model follow-up first to produce the two checkpoints. Then download the official Louisiana East archive and run the inference-only evaluation:

```powershell
.\.venv\Scripts\python -m pip install indexed_gzip==1.10.3
curl.exe -fL --retry 3 -C - -o data/Louisiana-East_Training_Public.tar.gz https://spacenet-dataset.s3.amazonaws.com/spacenet/SN8_floods/tarballs/Louisiana-East_Training_Public.tar.gz
.\.venv\Scripts\python louisiana_test.py --threads 4
```

Keep at least 450 MiB of free scratch space beyond the 3.34 GB archive. Indexed reads stage only one batch of TIFFs and crops at a time under `work/louisiana/`. Both models score the same unique eligible segments. Louisiana East is treated as one inspection area, with one top-20 list per model. The run saves a protocol, full predictions, both shortlists, and metrics in `results/louisiana/`. It records the archive, checkpoint, and original Germany result hashes.

## GPU results

[Read the Rutgers fine-tuning analysis](GPU_RESULTS.md) for validation comparisons, learning curves, and the next controlled experiments. Reproduce the comparison after downloading the GPU run outputs with `python analyze_gpu.py --verify-checkpoints`.

[Repeat controls and additional labeled data](DATA_EXPERIMENTS.md) documents the three-seed comparison and the completed FloodNet auxiliary-training experiment.

[Three-seed FloodNet replication](FLOODNET_REPEATS.md) reports the completed 85%, 80%, and 80% validation runs and their matching baselines.

## Independent Idalia evaluation

[Read the independent Florida test](INDEPENDENT_IDALIA.md). The three frozen FloodNet-assisted models found 0, 3, and 2 flooded roads in 20 checks on 321 previously unused Steinhatchee River roads after Hurricane Idalia. The 80–85% Germany validation range did not transfer. Ten post-event checkpoints were compared without fitting; all historical evaluations remain unchanged. The report includes the frozen protocol, crop evidence, full rankings, source attribution, verification, and reproduction commands.

## Multi-event road-focused experiment

[Read the completed multi-event results](MULTIEVENT_RESULTS.md). Rutgers job 1357150 trained on Germany west plus Harvey and Laura, selected on Ian, and tested once on Michael. Road-focused seeds found 3/3/2 flooded roads in 20 checks, versus 1/0/1 for matched global controls; previous FloodNet seeds found none. Mean focused recall was 44.4% on the six flooded Michael roads. All historical and Michael evaluations remain frozen. [Protocol and training details](MULTIEVENT_PLAN.md). Verify the saved comparison without rerunning training or inference using `python analyze_multievent.py --job 1357150 --verify-only`.

## Expanded validation and new events

[Expanded-event results](EVENT_EXPANSION_RESULTS.md): jobs1358081/1358082 completed training on2,037 segments and expanded validation to17,364 segments with255 positive labels. All22 models found20/20 on Florence, but the test has65 positive candidates and only1negative; a random shortlist finds19.70 positives on average. This result does not establish a best architecture or general100% precision. Florence uses the user-authorized reviewed extent-derived exposure standard and remains separate from direct road-annotation tests. All results are frozen. [Protocol and source details](EVENT_EXPANSION_PLAN.md).

SpaceNet imagery and annotations are licensed CC BY-SA 4.0. [SpaceNet 8 data and license](https://www.spacenet.ai/sn8-challenge/) · [Official label preparation](https://github.com/SpaceNetChallenge/SpaceNet8/blob/30ca30c2530c6a234d040f60a99a7366ff62d756/baseline/data_prep/geojson_prep.py) · [Official image alignment](https://github.com/SpaceNetChallenge/SpaceNet8/blob/30ca30c2530c6a234d040f60a99a7366ff62d756/baseline/datasets/datasets.py)
