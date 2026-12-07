# Project at a glance

**After the Flood** helps a mapping analyst choose which 20 known road segments to inspect first using historical imagery. It assigns each segment a ranking score for possible inundation. Original benchmarks use SpaceNet8 road-level flood labels; later studies use CRASAR road annotations or explicitly identified extent-derived exposure targets.

The latest [independent Valencia test](VALENCIA_RESULTS.md) compares22 frozen checkpoints on 3,966 road segments,61 mapped positive. Expanded focused models found18/18/19 in 20 checks (91.7% mean), matched global controls17/18/16 (85.0%), and FloodNet10/10/9 (48.3%). With one checked segment per source road, means are68.3%,55.0% and 26.7%. The 61 positive segments belong to 25 source ways. This is evidence on one new event and label standard; it does not establish verified road passability or universal accuracy. All previous evaluations remain frozen.

## What it does

1. Reads SpaceNet 8's road geometry, image mapping, and flood labels. The labels define the training target and are used to count hits during evaluation.
2. Aligns the after image to the before image's geographic grid. It makes matching crops around each known road and keeps repeated imagery and source roads from crossing Germany's retained geographic splits.
3. Turns each image crop into a feature vector with a frozen MobileNetV3-Small encoder. Small classifiers learn from Germany training labels. The post-event model uses after imagery. The revised paired model also compares both dates near the road and reduces the difference in image detail between dates.
4. Pools crop information into one score per segment, sorts the scores, and takes the first 20. The offline Germany demo lets you compare rankings, open image evidence, and reveal benchmark labels.

## What the metrics mean

- **Flooded roads found in 20** is the number of shortlisted segments labeled flooded. This is the project's main outcome.
- **Precision at 20** divides that number by 20. In Louisiana East, 12 hits means 60% precision and eight unflooded segments in the shortlist.
- **Recall at 20** divides by all flood-labeled candidates. In Louisiana East, 12 of 558 is about 2.2%. The analyst has a 20-road budget across 2,704 candidates.
- **Average precision (AP)** measures ranking quality across the whole list, with higher values rewarding flooded segments near the top. It is different from the share of correctly classified roads at a fixed threshold. This project reports ranking scores and does not establish calibrated probabilities, current road passability, or road closures.

## Results

| Evaluation | Candidates (flooded) | Model | Hits in 20 | Precision at 20 | AP |
| --- | ---: | --- | ---: | ---: | ---: |
| Germany east holdout | 233 (84) | Image change | 4 | 20% | 0.377 |
| Germany east holdout | 233 (84) | Original post-event | 15 | 75% | 0.674 |
| Germany east holdout | 233 (84) | Original paired | 10 | 50% | 0.476 |
| Louisiana East external test | 2,704 (558) | Original post-event | 11 | 55% | 0.409 |
| Louisiana East external test | 2,704 (558) | Revised paired | 12 | 60% | 0.492 |

The revision was selected using Germany validation data. It found 13 of 20 on validation (65% precision) versus 12 of 20 for the original post-event model. The revised model was evaluated externally in Louisiana East with both checkpoints frozen. The paired result in the Germany east table is from the original paired model. Louisiana East is one external region, so the observed one-road gain should be read in that context.

## Where to look

- [Setup, commands, and architecture](../../README.md)
- Project milestones, decisions, and experiments
- [Germany metrics](../../results/metrics.json) and [all Germany scores](../../results/predictions.csv)
- [Why the original paired model struggled](FOLLOWUP.md)
- [Louisiana metrics](../../results/louisiana/metrics.json) and [all Louisiana scores](../../results/louisiana/predictions.csv)
- [Louisiana shortlist differences with before-and-after crops](../../results/louisiana/review/README.md)

The data and imagery are from [SpaceNet 8](https://www.spacenet.ai/sn8-challenge/). The repository includes generated metrics, predictions, manifests, and selected image evidence. The setup instructions regenerate the raw-data-dependent caches, checkpoints, and full offline demo.
