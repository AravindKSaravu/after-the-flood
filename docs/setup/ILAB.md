# Rutgers iLab GPU training

The project connects through https://weblogin.cs.rutgers.edu using Rutgers NetID authentication. The verified account is aks291 on iLab1. The remote workspace is /common/users/aks291/after-the-flood.

A Slurm allocation successfully detected an NVIDIA RTX A4500 with CUDA-enabled PyTorch 2.13.0+cu126 in the Rutgers Python 3.13 environment.

## Upload and run

The local package is work/ilab-transfer/flood-ilab.tar.gz. It contains finetune.py, train_ilab.sbatch, and paired crops for the original 385 training and 207 validation roads. The package includes a filtered development manifest. Its stored manifest hash differs from the full evaluation manifest because the package contains only eligible development rows.

After transferring the package to the remote workspace, run:

```bash
cd /common/users/aks291/after-the-flood
tar -xzf flood-ilab.tar.gz
mkdir -p logs
sbatch train_ilab.sbatch
squeue -u "$USER"
```

The batch requests one GPU, 12 GB of memory, and two hours. It runs the post-event and paired models sequentially with the same seed and training settings. Each model fine-tunes the encoder's last three blocks and its classifier. Batch-normalization statistics stay frozen. Training samples one crop per road per epoch. Validation averages all crop scores per road and selects the checkpoint by hits in the first 20, with AP as the tie-breaker. Early stopping uses four epochs without improvement.

Monitor the log with `tail -f logs/flood-JOBID.log`. Check completion with `sacct -j JOBID --format=JobID,State,ExitCode,Elapsed`. Outputs are in work/finetune/JOBID-post and JOBID-paired, including best.pt, config.json, history.json, and validation_predictions.csv.

These are new development experiments. Validation selects a checkpoint from each run. The published Germany and Louisiana test results remain the reference measurements.

## Environment

Activate Rutgers' installed environment with:

```bash
source /common/system/venv/python313/bin/activate
```

The Slurm script activates it automatically. The first run downloads ImageNet encoder weights. Each output directory is new so an interrupted or subsequent job cannot overwrite an earlier checkpoint.

[Rutgers Slurm instructions](https://resources.cs.rutgers.edu/docs/scheduler-for-gpu-jobs/) · [Rutgers Python environments](https://resources.cs.rutgers.edu/docs/using-python-on-cs-linux-machines/)

The live scheduler rejected an explicit CPU-count request. The job script follows the verified scheduler behavior by omitting that request.

## Verified first run

Slurm job 1356620 completed on iLab2 with exit code 0:0 in 1 minute 12 seconds. Both model directories contain their checkpoint, configuration, training history, and validation predictions. These artifacts are on Rutgers storage.
