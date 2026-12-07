# Data expansion and repeat experiment

The project aims to rank known road segments so an analyst with a 20-road inspection budget finds more flood-labeled segments. We are testing whether training the image encoder produces a stable gain, and whether additional labeled road imagery improves transfer to a new location.

## Fixed repeat protocol

The original post-event GPU seed is 2026. Repeat fine-tuning with 2027 and 2028. Run the same neural head with an entirely frozen encoder for each of the three seeds. Every run uses the same 385 Germany training roads, 207 validation roads, crop inputs, augmentations, optimizer settings, and checkpoint rule. Select by validation hits at 20, then AP, with patience four and at most 15 epochs.

The frozen control updates the projection and classifier while preserving all encoder parameters and batch-normalization buffers. A local optimization-step check verified this behavior. The experiment compares encoder adaptation while holding the neural-head implementation fixed.

## Additional labeled data

FloodNet contains 2,343 drone images from Hurricane Harvey, including flooded-road and non-flooded-road pixel masks. The official training partition supplies auxiliary examples. Road patches are selected from its numeric masks on a fixed 256-pixel grid, with at least 8% labeled road pixels and at least 90% agreement among those road pixels. Keep up to eight patches per class per source image and resize them to the model's 128-pixel input. These correlated patches describe regions of roads visible in aerial imagery. Their counts should not be interpreted as independent full road segments. [Official FloodNet release](https://github.com/BinaLab/FloodNet-Supervised_v1.0)

The larger-data experiment pretrains the post-event model on those patches for two fixed epochs, resets optimizer state, then fine-tunes on the original Germany training roads. Germany validation selects the resulting checkpoint. This adds an event and changes the image viewpoint and scale, so the experiment measures whether that auxiliary stage transfers to our target imagery.

Sen1Floods11 is another public option with imagery across multiple flood events. Its water labels and 10 m imagery would require a different auxiliary task and input processing for our sub-meter RGB road classifier. [Official Sen1Floods11 release](https://github.com/cloudtostreet/Sen1Floods11)

The previously evaluated Louisiana East area remains an external benchmark for the existing models. Its labels are excluded from these new training jobs.

## Execution

Run the project environment with Paramiko installed:

```powershell
.\.venv\Scripts\python -m pip install paramiko
.\.venv\Scripts\python rutgers_repeat.py
.\.venv\Scripts\python rutgers_repeat.py --stage expanded
```

Each invocation asks for a Rutgers password in the terminal, checks the host against the existing SSH known-hosts file, uploads the scripts, submits a Slurm job, and downloads checkpoints and development results. It stores status under work/repeats or work/expanded. The password is held for login and is not saved to a file.

After both jobs finish:

```powershell
.\.venv\Scripts\python analyze_repeats.py
```

The repeat results are under results/data_experiments. The original result files are checked against work/experiment-reference.json before and after analysis.

## Repeat results

The matched heads tied in shortlist yield for every seed.

| Seed | Fine-tuned hits / 20 | Frozen-encoder hits / 20 | Fine-tuned AP | Frozen-encoder AP |
| --- | ---: | ---: | ---: | ---: |
| 2026 | 14 | 14 | 0.601 | 0.602 |
| 2027 | 15 | 15 | 0.556 | 0.536 |
| 2028 | 15 | 15 | 0.576 | 0.583 |
| Mean | 14.67 | 14.67 | 0.578 | 0.574 |

Both groups averaged 73.3% precision at 20. Across these three seeds, the standard deviation was 2.9 percentage points in each group. This measures training-seed variability on the same validation area, not geographic generalization.

All three control checkpoints preserved the original pretrained encoder state exactly. The two new fine-tuned runs changed 29 encoder state tensors each. The initial claim of improved validation precision after the first GPU run compared different heads and training procedures. This control isolates the encoder update and found zero additional top-20 hits for each seed.

[Machine-readable comparison](../../results/data_experiments/comparison.json) · [Encoder-state verification](../../results/data_experiments/encoder_verification.json)

## Larger-data result

FloodNet preparation read the 1,445 official training image/mask pairs. Of those, 850 images contributed 6,492 eligible road patches: 1,249 flooded and 5,243 unflooded. The pipeline excluded 595 images without an eligible road window and 14 mixed-label windows. Source masks, crop rules, and the downloaded archive SHA-256 are recorded in the provenance file.

After two fixed auxiliary epochs, the model fine-tuned on the same Germany training roads. Its selected checkpoint at Germany epoch 12 found 17 of 20 validation roads labeled flooded, giving 85% precision, 39.5% recall, and AP 0.644. The same seed without FloodNet found 14 of 20 with AP 0.601. The new shortlist added four flooded roads and dropped one flooded road, a net gain of three hits.

| Setup | Seeds | Flooded found in 20 | Precision at 20 | AP |
| --- | --- | ---: | ---: | ---: |
| Germany only, fine-tuned encoder | 2026/2027/2028 mean | 14.67 | 73.3% | 0.578 |
| Germany only, frozen encoder and same head | 2026/2027/2028 mean | 14.67 | 73.3% | 0.574 |
| FloodNet auxiliary training, then Germany fine-tuning | 2026 | 17 | 85% | 0.644 |

The auxiliary-data run also improved separately ranked validation strips. Central-west found 16 of 20 versus 14 for the same seed's Germany-only model. Central-east found seven versus six. These use separate budgets and candidate pools and cannot be summed into a single top-20 result. The low yield in central-east shows that geographic variability persists.

Reloading the auxiliary checkpoint locally reproduced all 20 shortlisted segment IDs and the 17 flooded hits. CPU/GPU scores differed slightly, with correlation above 0.99999 and AP differing by less than 0.00005. The report uses the saved GPU predictions.

This is a promising development result from one auxiliary-training seed. It adds an aerial dataset and additional optimization steps, so it does not isolate sample count alone. Crop counts include multiple correlated patches per image. The 85% result was selected on the same validation geography used in earlier experiments.

[Additional-data provenance](../../results/data_experiments/FloodNet-provenance.json) · [Checkpoint and geographic checks](../../results/data_experiments/expanded_verification.json)

## Meaning and next decision

The operational goal is to help an analyst spend a fixed 20-road inspection budget on more roads that SpaceNet labels flooded. A model should maintain that benefit across training seeds and new locations, while presenting image evidence for human review.

The matched controls show that the new neural head can match encoder fine-tuning on the current data. The auxiliary-data result supports investigating additional labeled road imagery as the next direction. The 385 Germany training segments represent 225 source road IDs, with only 95 flooded segments. This limits the diversity available to a trainable encoder even though it sees 2,710 cached training crops.

The next controlled step is to repeat the fixed FloodNet stage with seeds 2027 and 2028 and report every result. After choosing the model, assess it on a newly designated independent geography or event. The published Germany and Louisiana evaluation outputs retain their original hashes. Current GPU capacity completed the requested experiments, so purchasing more compute has no demonstrated benefit at this scale.

[Repeat comparison chart](../../results/data_experiments/repeat_comparison.png) · [Additional-data learning curve](../../results/data_experiments/data_comparison.png)
