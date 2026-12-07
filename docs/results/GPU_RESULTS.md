# GPU training analysis

The GPU post-event model improved the Germany validation shortlist from 12 to 14 flood-labeled roads in the first 20 checks. The GPU paired model found 11, compared with 13 for the revised frozen paired model.

These comparisons use the same 207 validation segments, including 43 labeled flooded. The models trained on the original 385 training segments. The GPU runs use seed 2026 and select their checkpoints using validation hits at 20, with average precision as the tie-breaker.

| Model | Flooded found in 20 | Precision at 20 | Recall at 20 | Average precision |
| --- | ---: | ---: | ---: | ---: |
| Original frozen post-event | 12 | 60% | 27.9% | 0.546 |
| Original frozen paired | 6 | 30% | 14.0% | 0.310 |
| Revised frozen paired | 13 | 65% | 30.2% | 0.528 |
| GPU fine-tuned post-event | 14 | 70% | 32.6% | 0.601 |
| GPU fine-tuned paired | 11 | 55% | 25.6% | 0.420 |

[Learning curves and comparison](../../results/gpu_analysis/comparison.png) · [Analysis and provenance](../../results/gpu_analysis/analysis.json) · [All validation scores](../../results/gpu_analysis/validation_comparison.csv)

## What improved

The fine-tuned post-event model gained two flooded roads over the original post-event model and one over the revised frozen paired model. Relative to the original post-event shortlist, it retained 14 of the same segments, added four flooded segments, and dropped two flooded segments.

Its best checkpoint was epoch 5 with AP 0.601. The top-20 yield remained at 14 from epoch 3 through epoch 9. AP varied after epoch 5, while training loss kept falling from 0.438 at epoch 5 to 0.378 at epoch 9. Early stopping ended the run after four epochs without an improvement in its checkpoint-selection criterion.

The same selected post-event checkpoint also improved yield when each validation strip was ranked separately with its own budget of 20.

| Validation strip | Candidates (flooded) | Original frozen post-event | Revised frozen paired | GPU post-event | GPU paired |
| --- | ---: | ---: | ---: | ---: | ---: |
| Central-west | 141 (29) | 13 | 13 | 14 | 14 |
| Central-east | 66 (14) | 5 | 4 | 6 | 3 |

Each strip has its own candidate list. Those strip counts cannot be added to describe a single 20-road budget across validation.

## Why the paired result still struggled

The GPU paired checkpoint peaked at epoch 2 with 11 hits and AP 0.420. Training loss fell from 0.428 at that epoch to 0.319 by epoch 6, while validation hits fell to nine and AP to 0.335. That divergence is consistent with overfitting. Continuing the same run for more epochs has little support in this history.

The GPU paired run used concatenated whole-crop before, after, and difference embeddings with a learned projection. The revised frozen paired model used an explicit post-event branch, road-focused features, and resolution matching. The GPU run therefore changes several choices at once. Its result measures this particular fine-tuning implementation and does not establish that fine-tuning the revised architecture would make it worse.

The GPU paired model's 73,728 additional projection parameters and its new temporal inputs offer more ways to fit the 385-road training set. Brightness and blur augmentation differ independently between dates, and whole-crop averaging can obscure local road evidence. These are implementation-based hypotheses to test with controlled development experiments.

## What to do next

1. Use the fine-tuned post-event checkpoint as the leading new development candidate. Repeat the same fixed training settings with seeds 2027 and 2028, keeping every run's results. Check whether the two-road validation gain is consistent.
2. Add a frozen-encoder control with the same neural head, crop sampling, augmentation, and optimization settings. The current comparison also changes the classifier from a PCA/logistic head to a nonlinear head. This control can help identify whether updating the encoder caused the improvement.
3. Test one paired design that retains the post-event branch and limits the temporal branch, using the same road-focused inputs as the successful revised baseline. Include an ablation for independent date augmentation before expanding the search.
4. Evaluate the chosen design on a newly designated independent area or event after selection. The existing Germany and Louisiana test results are the historical reference. The 70% result is a selected validation estimate from one seed.

The Rutgers GPU completed both training runs in 1 minute 12 seconds. The observed bottleneck is model selection and generalization, with enough compute now available for small controlled experiments.

## Verification and reproduction

Both downloaded checkpoints were reloaded locally and scored on the same validation crops. Their top-20 segment sets and flooded counts matched the saved GPU predictions exactly. CPU scores had maximum absolute differences below 0.009 and AP differences below 0.00025, with score correlations above 0.99999. The table uses the saved GPU predictions.

The archived configs, histories, and validation CSVs are under results/gpu_analysis/gpu_post and gpu_paired. Checkpoints are stored locally under work/finetune/rutgers/1356620-post and 1356620-paired and remain on Rutgers storage. SHA-256 fingerprints for every source artifact are recorded in analysis.json. Both published evaluation hash sets matched the original audit before and after analysis.

Run from the project environment after downloading the Rutgers outputs:

```powershell
.\.venv\Scripts\python analyze_gpu.py --verify-checkpoints
```
