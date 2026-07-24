#!/usr/bin/env python3
"""Train the custom Go2 low-level locomotion task with RSL-RL."""

from __future__ import annotations

import argparse
import os
import time
from datetime import datetime

from isaaclab.app import AppLauncher


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the custom self-trained Go2 low-level locomotion policy."
    )
    parser.add_argument(
        "--task",
        type=str,
        default="Isaac-Go2-Low-Level-Flat-v0",
        help="Registered task name.",
    )
    parser.add_argument("--num_envs", type=int, default=4096)
    parser.add_argument("--max_iterations", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run_name", type=str, default="")
    AppLauncher.add_app_launcher_args(parser)
    return parser


parser = build_parser()
parser.add_argument(
    "--resume_checkpoint",
    type=str,
    default=None,
    help="Absolute RSL-RL checkpoint path to resume.",
)

args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

import isaac_go2_low_level_rl  # noqa: F401
from isaac_go2_low_level_rl.tasks.manager_based.locomotion.velocity.agents.rsl_rl_ppo_cfg import (
    Go2LowLevelPPORunnerCfg,
)
from isaac_go2_low_level_rl.tasks.manager_based.locomotion.velocity.go2_low_level_env_cfg import (
    Go2LowLevelEnvCfg,
)


torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


def main() -> None:
    if args_cli.num_envs <= 0:
        raise ValueError("--num_envs must be positive.")
    if args_cli.max_iterations <= 0:
        raise ValueError("--max_iterations must be positive.")

    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
    )
    agent_cfg = Go2LowLevelPPORunnerCfg()

    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed
    env_cfg.sim.device = args_cli.device

    agent_cfg.seed = args_cli.seed
    agent_cfg.device = args_cli.device
    agent_cfg.max_iterations = args_cli.max_iterations
    if args_cli.run_name:
        agent_cfg.run_name = args_cli.run_name

    log_root = os.path.abspath(
        os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    )
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir_name = timestamp
    if agent_cfg.run_name:
        run_dir_name += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root, run_dir_name)
    os.makedirs(os.path.join(log_dir, "params"), exist_ok=True)

    print(f"[INFO] Task: {args_cli.task}")
    print(f"[INFO] Environments: {env_cfg.scene.num_envs}")
    print(f"[INFO] Device: {args_cli.device}")
    print(f"[INFO] Logging directory: {log_dir}")

    env_cfg.log_dir = log_dir
    env = gym.make(args_cli.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    runner = OnPolicyRunner(
        env,
        agent_cfg.to_dict(),
        log_dir=log_dir,
        device=agent_cfg.device,
    )

    # GO2_RESUME_CHECKPOINT_V1
    if args_cli.resume_checkpoint:
        resume_checkpoint = os.path.abspath(args_cli.resume_checkpoint)
        if not os.path.isfile(resume_checkpoint):
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_checkpoint}")
        print(f"[INFO] Loading resume checkpoint: {resume_checkpoint}")
        runner.load(resume_checkpoint, load_optimizer=True)
    runner.add_git_repo_to_log(__file__)

    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    start_time = time.time()
    runner.learn(
        num_learning_iterations=agent_cfg.max_iterations,
        init_at_random_ep_len=True,
    )
    print(f"[INFO] Training time: {time.time() - start_time:.2f} seconds")

    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
