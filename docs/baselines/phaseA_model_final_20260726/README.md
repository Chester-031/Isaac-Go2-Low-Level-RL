# Phase-A model-final baseline

This directory identifies the exact pre-hyperparameter-tuning
implementation used by the accepted Phase-A training run.

## Training run

- Run: `go2_soccer_phaseA_512e_2000it_final_20260726_223401`
- Environments: 512
- PPO iterations: 2,000
- High-level transitions: 24,576,000
- Warm-start/tuning overrides: none
- High-level observation: 17
- High-level action: `[vx, vy, wz]`
- Frozen low-level observation: 48
- Frozen low-level joint action: 12

## Corresponding artifacts

- High-level checkpoint filename: `model_final.pt`
- Low-level checkpoint filename: `model_1548.pt`
- Verified real-time video:
  `phaseA_model_final_realtime.mp4`
- Verified complete-return chart:
  `phaseA_model_final_training_return_full_0-1999.png`

The checkpoint and video files are intentionally not committed to Git.
Their SHA-256 identifiers and the resolved Phase-A contract are stored
here for reproducibility.

## Important source choice

The committed high-level training script and Slurm launcher were copied
from the immutable accepted formal-training snapshot, not from the later
hyperparameter-sweep working tree.
