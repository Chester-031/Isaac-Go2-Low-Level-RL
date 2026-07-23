# Isaac-Go2-Low-Level-RL

A clean Isaac Lab 2.3.2 project for training a Unitree Go2 low-level
locomotion policy with PPO from random initialization.

## Research role

This repository implements stage 1 of the robot-soccer research plan:

1. train robust Go2 low-level locomotion from scratch;
2. freeze and reuse the locomotion policy;
3. train a separate physical-contact kick policy;
4. train a high-level soccer policy;
5. extend to two-team self-play and zero-sum games.

The current repository is limited to stage 1. It does not include Franklin
86-dimensional observations, the 13-action soccer interface, ball or goal
logic, kick code, self-play code, or old soccer-project copies.

## One Go2 per environment

Each environment contains exactly **one Unitree Go2**.

`NUM_ENVS` is the number of parallel copies used to collect PPO experience:

- `NUM_ENVS=64`: 64 independent copies of the same one-Go2 task;
- `NUM_ENVS=2048`: 2048 independent copies of the same one-Go2 task.

This remains single-robot locomotion training. It is not multi-robot soccer.

## Policy contract

### Commands

```text
vx        commanded forward/backward velocity
vy        commanded lateral velocity
yaw_rate  commanded yaw rate
```

### Main observation groups

```text
base angular velocity
projected gravity
velocity command
joint positions relative to the default pose
joint velocities
previous action
```

The resolved observation configuration used by each run is saved with the
training output.

### Actions

```text
12 relative Go2 joint-position targets
```

No scripted gait, fixed leg trajectory, hand-authored joint schedule,
inverse-kinematics motion template, or pretrained actor is used as the final
control policy.

## Training objectives

The policy is trained to learn:

- stable standing;
- forward and backward locomotion;
- left and right lateral locomotion;
- left and right yaw turning;
- continuous velocity-command tracking;
- posture stability;
- smooth joint actions;
- recovery from randomized disturbances;
- avoidance of falls and undesired body contact.

The behavior must emerge from PPO reward optimization rather than from a
handwritten gait state machine.

## Random initialization

All formal stage-1 runs start from a randomly initialized actor.

The training command does not use:

```text
--checkpoint
--resume
--use_pretrained_checkpoint
```

Official Isaac Lab Go2 checkpoints may later be used only as an evaluation
baseline.

## Custom task

```text
Isaac-Go2-Low-Level-Flat-v0
```

The task is registered by this repository. It does not load an official Go2
policy checkpoint.

## Repository layout

```text
Isaac-Go2-Low-Level-RL/
├── README.md
├── .gitignore
├── init_git_remote.sh
├── cluster/
│   └── train_go2_low_level.sbatch
├── scripts/
│   └── rsl_rl/
│       └── train.py
└── source/
    └── isaac_go2_low_level_rl/
        ├── setup.py
        └── isaac_go2_low_level_rl/
            └── tasks/
                └── manager_based/
                    └── locomotion/
                        └── velocity/
                            ├── go2_low_level_env_cfg.py
                            └── agents/
                                └── rsl_rl_ppo_cfg.py
```

The required `__init__.py` registration files are also included.

## One formal training chain

```text
cluster/train_go2_low_level.sbatch
        |
        v
scripts/rsl_rl/train.py
        |
        v
Isaac-Go2-Low-Level-Flat-v0
        |
        +--> go2_low_level_env_cfg.py
        +--> agents/rsl_rl_ppo_cfg.py
        |
        v
RSL-RL PPO
        |
        v
resolved configs, TensorBoard data, and checkpoints
```

The 64-environment pilot and the 2048-environment long run use this same
chain. The pilot is not a separate implementation.

Do not create a second locomotion training path merely because long training
has started. Add a new task variant only when the task contract changes
materially, such as a future 6D-command task.

## Requirements

- Isaac Sim compatible with Isaac Lab 2.3.2;
- Isaac Lab 2.3.2;
- `isaaclab_rl`;
- `isaaclab_tasks`;
- `isaaclab_assets`;
- compatible RSL-RL;
- CUDA-capable compute node.

Cluster Python:

```text
/scratch/lj2634/envs/isaaclab232_v2/bin/python
```

Cluster project:

```text
/scratch/lj2634/Isaac-Go2-Low-Level-RL
```

## Slurm configuration

Validated account:

```text
torch_pr_1066_general
```

Validated L40S request:

```text
partition: l40s_public
GRES:      gpu:l40s:1
```

The account is supplied at submission time rather than hardcoded in the
repository script.

Resource validation:

```bash
cd /scratch/lj2634/Isaac-Go2-Low-Level-RL

sbatch --test-only \
  --account=torch_pr_1066_general \
  --partition=l40s_public \
  --gres=gpu:l40s:1 \
  --export=ALL,NUM_ENVS=64,MAX_ITERATIONS=5 \
  cluster/train_go2_low_level.sbatch
```

Do not run Isaac Sim or the training `srun` command directly on a login node.

## Pilot: 64 environments, 5 iterations

```bash
cd /scratch/lj2634/Isaac-Go2-Low-Level-RL

ACCOUNT="torch_pr_1066_general"
RUN_NAME="go2_low_level_pilot_64e_5it_$(date +%Y%m%d_%H%M%S)"
RUN_DIR="/scratch/lj2634/runs/go2_low_level/${RUN_NAME}"

mkdir -p "${RUN_DIR}"

sbatch --parsable \
  --account="${ACCOUNT}" \
  --partition=l40s_public \
  --gres=gpu:l40s:1 \
  --time=01:00:00 \
  --output="${RUN_DIR}/slurm-%j.out" \
  --error="${RUN_DIR}/slurm-%j.err" \
  --export=ALL,NUM_ENVS=64,MAX_ITERATIONS=5,SEED=42,RUN_NAME="${RUN_NAME}",RUN_DIR="${RUN_DIR}" \
  cluster/train_go2_low_level.sbatch
```

The end-to-end chain is validated only after the batch job has:

- entered an L40S compute node;
- created the custom task;
- completed the first environment step;
- entered PPO iterations;
- produced finite reward, loss, and action values;
- written resolved environment and agent configurations;
- written a TensorBoard event;
- written at least one checkpoint.

A successful `sbatch --test-only` validates Slurm resource selection only.

## Long run: 2048 environments, 1500 iterations

Start this only after the formal pilot passes.

```bash
cd /scratch/lj2634/Isaac-Go2-Low-Level-RL

ACCOUNT="torch_pr_1066_general"
RUN_NAME="go2_low_level_2048e_1500it_$(date +%Y%m%d_%H%M%S)"
RUN_DIR="/scratch/lj2634/runs/go2_low_level/${RUN_NAME}"

mkdir -p "${RUN_DIR}"

sbatch --parsable \
  --account="${ACCOUNT}" \
  --partition=l40s_public \
  --gres=gpu:l40s:1 \
  --time=24:00:00 \
  --output="${RUN_DIR}/slurm-%j.out" \
  --error="${RUN_DIR}/slurm-%j.err" \
  --export=ALL,NUM_ENVS=2048,MAX_ITERATIONS=1500,SEED=42,RUN_NAME="${RUN_NAME}",RUN_DIR="${RUN_DIR}" \
  cluster/train_go2_low_level.sbatch
```

Reduce `NUM_ENVS` only if actual L40S memory or throughput measurements require
it. Keep the same task, observations, actions, rewards, and random
initialization between the pilot and the first long run.

## Run outputs

Large generated files are stored outside Git under:

```text
/scratch/lj2634/runs/go2_low_level/
```

Each run should contain or reference:

```text
Git commit, branch, status, and tracked files
Python, PyTorch, CUDA, Isaac Sim, Isaac Lab, and RSL-RL versions
GPU and Slurm information
task name and seed
num_envs and max_iterations
resolved environment and PPO configurations
stdout and stderr
TensorBoard events
checkpoints
```

Normal RSL-RL output is expected under the selected run directory, for
example:

```text
<RUN_DIR>/logs/rsl_rl/go2_low_level/<timestamp>_<run_name>/
```

Use the actual generated path and checkpoint names from the run output.

## Development rules

- Keep one production training entry point for the current locomotion task.
- Do not add duplicate smoke, bootstrap, or debug training pipelines.
- Fix only failures observed in real batch-job logs.
- Keep generated logs and checkpoints out of Git.
- Commit configuration changes before long training.
- Record the exact Git commit used by every run.
- Use the same frozen low-level checkpoint for both teams in future self-play.

## Stage boundaries

```text
stage 1: low-level locomotion PPO                 current repository
stage 2: frozen locomotion integration            later integration work
stage 3: physical-contact kick RL                 separate task/module
stage 4: high-level soccer RL                     separate task/module
stage 5: two-team self-play and zero-sum games    separate high-level work
```

A later 6D locomotion variant may add:

```text
vx, vy, yaw_rate, roll, pitch, body_height
```

Implement it as a clearly named task variant instead of silently changing the
reproducibility contract of the first 3D-command baseline.
