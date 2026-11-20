# FloodNet repeat results

The two new seeds reached 80% validation precision, compared with 85% for the original seed. Across all three seeds, precision averaged 81.7%, with a standard deviation of 2.9 percentage points.

All runs ranked the same 207 Germany validation segments, including 43 labeled flooded. Checkpoints were selected by flooded segments found in the first 20 checks, then average precision.

| Seed | Germany-only flooded found / 20 | FloodNet-assisted flooded found / 20 | FloodNet precision at 20 | FloodNet AP | Additional flooded found |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2026 | 14 | 17 | 85% | 0.644 | 3 |
| 2027 | 15 | 16 | 80% | 0.624 | 1 |
| 2028 | 15 | 16 | 80% | 0.637 | 1 |
| Mean | 14.67 | 16.33 | 81.7% | 0.635 | 1.67 |

Germany-only fine-tuning and the matched frozen-encoder control each averaged 73.3% precision. FloodNet-assisted training improved the shortlist for every matched seed. Its average precision also exceeded Germany-only fine-tuning for each seed.

The exact 85% result did not repeat in the two additional runs. The consistent finding is a validation gain of one to three flooded roads per 20 checks, with observed precision from 80% to 85%.

## Training protocol and live view

Rutgers Slurm job 1357051 completed seeds 2027 and 2028 on iLab2 with an NVIDIA RTX A4500. The job reused the original 6,492 FloodNet road patches from 850 official training images, checked both training manifest hashes, and used the existing trainer. Each seed trained two auxiliary epochs before Germany fine-tuning, with at most 15 Germany epochs and early stopping after four epochs without improvement.

Seed 2027 selected Germany epoch 4 and stopped after epoch 8. Seed 2028 selected epoch 9 and stopped after epoch 13. The original seed 2026 selected epoch 12.

The submission helper streams real Slurm output to PowerShell and saves a synchronized log under work/expanded_repeats/. A read-only localhost log view was opened beside the chat while the second seed was training. Both new runs are now complete and their outputs are downloaded.

```powershell
.\.venv\Scripts\python rutgers_repeat.py --stage expanded-repeat
```

That command submits a new repeat job. The existing downloaded results can be analyzed without submitting any training:

```powershell
.\.venv\Scripts\python analyze_floodnet_seeds.py
```

## Geographic variability

Each validation strip was also ranked separately with its own 20-road budget.

| Seed | Central-west flooded found / 20 | Central-east flooded found / 20 |
| --- | ---: | ---: |
| 2026 | 16 | 7 |
| 2027 | 17 | 8 |
| 2028 | 17 | 7 |

Central-west has 141 candidates, 29 labeled flooded. Central-east has 66 candidates, 14 labeled flooded. These diagnostic strip counts describe separate candidate pools and cannot be added to describe the overall top 20. The disparity persists across seeds and limits claims of geographic robustness.

## What the result establishes

The extra-data training protocol produced a repeatable improvement on this validation area. The goal remains a reliable shortlist for analysts who can inspect only 20 known roads. Training-seed consistency is one part of that requirement. Performance on a newly designated independent geography or event remains to be measured.

These are selected validation estimates from three seeds. Every seed uses the same area, labels, and image event, so the results do not constitute three independent geographic tests. The auxiliary stage also adds optimization steps and a drone-imagery domain. The comparison measures that complete training protocol.

The next step is to freeze the model-selection rule and training protocol, designate a fresh geographic evaluation, and run the comparison once. A newly chosen evaluation area is needed to assess whether the 80–85% validation range transfers.

## Verification

All prediction IDs and labels matched the original validation candidate set. Scores reproduced the reported hit counts and AP, and selected checkpoint metadata matched the archived histories. Both training manifests and auxiliary sample counts matched the original FloodNet-assisted run. All 3,845 pre-existing result files retained their recorded hashes.

[All comparison metrics](results/floodnet_repeats/comparison.json) · [Comparison and learning curves](results/floodnet_repeats/comparison.png)


Both new checkpoints were also reloaded locally and produced the same top-20 segment sets and flooded counts. Small CPU/GPU score differences are recorded in [checkpoint verification](results/floodnet_repeats/checkpoint_verification.json).
