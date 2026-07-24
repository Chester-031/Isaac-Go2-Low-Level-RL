"""Deterministic Round-2 locomotion acceptance video for Go2."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

import cli_args

parser = argparse.ArgumentParser(
    description="Evaluate Go2 locomotion with fixed velocity commands."
)
parser.add_argument(
    "--acceptance_dir",
    type=str,
    required=True,
    help="Directory for the video and metrics.",
)
parser.add_argument(
    "--segment_steps",
    type=int,
    default=100,
    help="Number of policy steps per command segment.",
)
parser.add_argument(
    "--render_every",
    type=int,
    default=2,
    help=(
        "Render one video frame every N control steps; "
        "metrics are still recorded every step."
    ),
)
parser.add_argument(
    "--num_envs",
    type=int,
    default=1,
)
parser.add_argument(
    "--task",
    type=str,
    default="Isaac-Go2-Low-Level-Round2-v0",
)
parser.add_argument(
    "--agent",
    type=str,
    default="rsl_rl_cfg_entry_point",
)
parser.add_argument("--seed", type=int, default=43)

cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)

args_cli, hydra_args = parser.parse_known_args()

# Headless RGB rendering is always required for this script.
args_cli.enable_cameras = True

sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import time

import gymnasium as gym
import imageio_ffmpeg
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab_rl.rsl_rl import (
    RslRlBaseRunnerCfg,
    RslRlVecEnvWrapper,
)
from isaaclab_tasks.utils.hydra import hydra_task_config

import isaaclab_tasks  # noqa: F401
import isaac_go2_low_level_rl.tasks  # noqa: F401


def normalize_frame(frame: object) -> np.ndarray:
    """Convert an Isaac render result to contiguous RGB uint8."""

    if isinstance(frame, (tuple, list)):
        if not frame:
            raise RuntimeError("Renderer returned an empty frame sequence.")
        frame = frame[0]

    array = np.asarray(frame)

    if array.ndim == 4:
        array = array[0]

    if array.ndim != 3:
        raise RuntimeError(
            f"Unexpected rendered frame shape: {array.shape}"
        )

    if array.shape[-1] == 4:
        array = array[..., :3]

    if array.shape[-1] != 3:
        raise RuntimeError(
            f"Expected RGB/RGBA frame, received: {array.shape}"
        )

    if array.dtype != np.uint8:
        array = array.astype(np.float32)

        if float(array.max()) <= 1.0:
            array *= 255.0

        array = np.clip(array, 0.0, 255.0).astype(np.uint8)

    return np.ascontiguousarray(array)


def load_overlay_font() -> ImageFont.ImageFont:
    """Load a readable font, with a built-in fallback."""

    candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    )

    for candidate in candidates:
        if os.path.isfile(candidate):
            return ImageFont.truetype(candidate, size=20)

    return ImageFont.load_default()


def get_policy_observation(env: RslRlVecEnvWrapper):
    """Handle RSL-RL wrapper return differences safely."""

    result = env.get_observations()

    if isinstance(result, tuple):
        return result[0]

    return result


@hydra_task_config(args_cli.task, args_cli.agent)
def main(
    env_cfg: ManagerBasedRLEnvCfg
    | DirectRLEnvCfg
    | DirectMARLEnvCfg,
    agent_cfg: RslRlBaseRunnerCfg,
) -> None:
    """Run the deterministic command acceptance sequence."""

    if args_cli.segment_steps <= 0:
        raise ValueError("--segment_steps must be positive.")

    if args_cli.render_every <= 0:
        raise ValueError("--render_every must be positive.")

    if not args_cli.checkpoint:
        raise ValueError("--checkpoint is required.")

    checkpoint = Path(args_cli.checkpoint).expanduser().resolve()

    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Checkpoint does not exist: {checkpoint}"
        )

    output_dir = Path(args_cli.acceptance_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    video_path = output_dir / "round2_axis_acceptance.mp4"
    metrics_path = output_dir / "acceptance_metrics.csv"
    summary_path = output_dir / "segment_summary.csv"
    metadata_path = output_dir / "acceptance_metadata.json"

    agent_cfg = cli_args.update_rsl_rl_cfg(
        agent_cfg,
        args_cli,
    )

    env_cfg.scene.num_envs = 1
    env_cfg.seed = args_cli.seed
    env_cfg.sim.device = (
        args_cli.device
        if args_cli.device is not None
        else env_cfg.sim.device
    )
    env_cfg.log_dir = str(output_dir)

    raw_env = gym.make(
        args_cli.task,
        cfg=env_cfg,
        render_mode="rgb_array",
    )

    if isinstance(raw_env.unwrapped, DirectMARLEnv):
        raw_env = multi_agent_to_single_agent(raw_env)

    env = RslRlVecEnvWrapper(
        raw_env,
        clip_actions=agent_cfg.clip_actions,
    )

    print(f"[INFO] Loading checkpoint: {checkpoint}")

    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(
            env,
            agent_cfg.to_dict(),
            log_dir=None,
            device=agent_cfg.device,
        )
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(
            env,
            agent_cfg.to_dict(),
            log_dir=None,
            device=agent_cfg.device,
        )
    else:
        raise ValueError(
            f"Unsupported runner class: {agent_cfg.class_name}"
        )

    runner.load(str(checkpoint))

    policy = runner.get_inference_policy(
        device=env.unwrapped.device
    )

    try:
        policy_nn = runner.alg.policy
    except AttributeError:
        policy_nn = runner.alg.actor_critic

    base_env = env.unwrapped
    robot = base_env.scene["robot"]
    command_term = base_env.command_manager.get_term(
        "base_velocity"
    )

    required_attributes = (
        "vel_command_b",
        "time_left",
        "is_standing_env",
        "is_heading_env",
        "heading_target",
    )

    for attribute in required_attributes:
        if not hasattr(command_term, attribute):
            raise AttributeError(
                "The base_velocity command term does not expose "
                f"required attribute: {attribute}"
            )

    command_device = command_term.vel_command_b.device
    command_dtype = command_term.vel_command_b.dtype

    def set_command(command: tuple[float, float, float]) -> None:
        tensor = torch.tensor(
            command,
            device=command_device,
            dtype=command_dtype,
        )

        command_term.vel_command_b[:, :] = tensor
        command_term.time_left.fill_(1.0e6)
        command_term.is_heading_env.fill_(False)
        command_term.heading_target.zero_()

        is_standing = all(abs(value) < 1.0e-8 for value in command)
        command_term.is_standing_env.fill_(is_standing)

    # Body-frame convention: +x forward, +y left, +yaw counter-clockwise.
    segments = (
        ("stand", (0.00, 0.00, 0.00)),
        ("forward", (0.45, 0.00, 0.00)),
        ("backward", (-0.40, 0.00, 0.00)),
        ("left (+vy)", (0.00, 0.30, 0.00)),
        ("right (-vy)", (0.00, -0.30, 0.00)),
        ("turn left (+wz)", (0.00, 0.00, 0.60)),
        ("turn right (-wz)", (0.00, 0.00, -0.60)),
        ("stop", (0.00, 0.00, 0.00)),
    )

    total_steps = len(segments) * args_cli.segment_steps
    dt = float(base_env.step_dt)
    control_fps = max(1, int(round(1.0 / dt)))
    fps = max(
        1,
        int(round(control_fps / args_cli.render_every)),
    )

    try:
        base_env.sim.set_camera_view(
            eye=(3.2, 3.2, 2.4),
            target=(0.0, 0.0, 0.35),
        )
    except Exception as error:
        print(
            "[WARNING] Explicit camera setup failed; "
            f"using the existing viewport: {error}"
        )

    set_command(segments[0][1])
    obs = get_policy_observation(env)

    for _ in range(16):
        base_env.sim.render()

    initial_frame = normalize_frame(raw_env.render())
    height, width = initial_frame.shape[:2]

    font = load_overlay_font()

    writer = imageio_ffmpeg.write_frames(
        str(video_path),
        (width, height),
        fps=fps,
        codec="libx264",
        quality=7,
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        macro_block_size=16,
        ffmpeg_log_level="warning",
    )

    rows: list[dict[str, object]] = []
    scene_means: list[float] = []
    scene_stds: list[float] = []

    initial_height = float(
        robot.data.root_pos_w[0, 2].detach().cpu().item()
    )

    writer.send(None)

    try:
        for step in range(total_steps):
            start_time = time.time()

            segment_index = step // args_cli.segment_steps
            phase, command = segments[segment_index]
            phase_step = step % args_cli.segment_steps

            if phase_step == 0:
                print(
                    "[ACCEPTANCE_PROGRESS] "
                    f"phase={segment_index + 1}/{len(segments)} "
                    f"name={phase!r} command={command}",
                    flush=True,
                )

            set_command(command)

            # Recompute observations after setting the deterministic command.
            obs = get_policy_observation(env)

            with torch.inference_mode():
                actions = policy(obs)
                obs, rewards, dones, _ = env.step(actions)
                policy_nn.reset(dones)

            linear_velocity = (
                robot.data.root_lin_vel_b[0]
                .detach()
                .cpu()
                .numpy()
            )
            angular_velocity = (
                robot.data.root_ang_vel_b[0]
                .detach()
                .cpu()
                .numpy()
            )
            base_height = float(
                robot.data.root_pos_w[0, 2]
                .detach()
                .cpu()
                .item()
            )

            reward_value = float(
                rewards[0].detach().cpu().item()
            )
            done_value = bool(
                dones[0].detach().cpu().item()
            )

            # FAST_VIDEO_RENDER_STRIDE_V1
            if step % args_cli.render_every == 0:
                frame = normalize_frame(raw_env.render())

                scene_means.append(float(frame.mean()))
                scene_stds.append(float(frame.std()))

                image = Image.fromarray(frame)
                draw = ImageDraw.Draw(image)

                overlay_height = 112
                draw.rectangle(
                    (0, 0, width, overlay_height),
                    fill=(0, 0, 0),
                )

                line_1 = (
                    f"Phase {segment_index + 1}/{len(segments)}: "
                    f"{phase}   step {phase_step + 1}/"
                    f"{args_cli.segment_steps}"
                )
                line_2 = (
                    "cmd [vx vy wz] = "
                    f"[{command[0]:+.2f} "
                    f"{command[1]:+.2f} "
                    f"{command[2]:+.2f}]"
                )
                line_3 = (
                    "actual [vx vy wz] = "
                    f"[{linear_velocity[0]:+.2f} "
                    f"{linear_velocity[1]:+.2f} "
                    f"{angular_velocity[2]:+.2f}]   "
                    f"height={base_height:.3f} m   "
                    f"reset={int(done_value)}"
                )

                draw.text(
                    (14, 10),
                    line_1,
                    font=font,
                    fill=(255, 255, 255),
                )
                draw.text(
                    (14, 42),
                    line_2,
                    font=font,
                    fill=(255, 255, 255),
                )
                draw.text(
                    (14, 74),
                    line_3,
                    font=font,
                    fill=(255, 255, 255),
                )

                encoded_frame = np.ascontiguousarray(
                    np.asarray(image),
                    dtype=np.uint8,
                )
                writer.send(encoded_frame.tobytes())

            rows.append(
                {
                    "step": step,
                    "time_s": step * dt,
                    "phase_index": segment_index,
                    "phase": phase,
                    "phase_step": phase_step,
                    "cmd_vx": command[0],
                    "cmd_vy": command[1],
                    "cmd_wz": command[2],
                    "actual_vx": float(linear_velocity[0]),
                    "actual_vy": float(linear_velocity[1]),
                    "actual_vz": float(linear_velocity[2]),
                    "actual_wx": float(angular_velocity[0]),
                    "actual_wy": float(angular_velocity[1]),
                    "actual_wz": float(angular_velocity[2]),
                    "base_height": base_height,
                    "reward": reward_value,
                    "reset": int(done_value),
                }
            )

            # No wall-clock throttling during headless acceptance.

    finally:
        writer.close()
        env.close()

    if not rows:
        raise RuntimeError("No acceptance samples were recorded.")

    # This checks the scene before adding the text overlay.
    if max(scene_stds, default=0.0) < 2.0:
        raise RuntimeError(
            "RENDER_VALIDATION_FAILED: rendered scene contains "
            "insufficient pixel variation."
        )

    fieldnames = list(rows[0].keys())

    with metrics_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer_csv = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer_csv.writeheader()
        writer_csv.writerows(rows)

    summary_rows: list[dict[str, object]] = []
    settle_steps = min(25, max(1, args_cli.segment_steps // 4))

    for segment_index, (phase, command) in enumerate(segments):
        phase_rows = [
            row
            for row in rows
            if int(row["phase_index"]) == segment_index
        ]
        evaluation_rows = phase_rows[settle_steps:] or phase_rows

        cmd_vx, cmd_vy, cmd_wz = command

        if abs(cmd_vx) > 0:
            primary_name = "vx"
            primary_command = cmd_vx
            primary_values = [
                float(row["actual_vx"])
                for row in evaluation_rows
            ]
            cross_values = [
                abs(float(row["actual_vy"]))
                for row in evaluation_rows
            ]
            mae_limit = 0.35
        elif abs(cmd_vy) > 0:
            primary_name = "vy"
            primary_command = cmd_vy
            primary_values = [
                float(row["actual_vy"])
                for row in evaluation_rows
            ]
            cross_values = [
                abs(float(row["actual_vx"]))
                for row in evaluation_rows
            ]
            mae_limit = 0.35
        elif abs(cmd_wz) > 0:
            primary_name = "wz"
            primary_command = cmd_wz
            primary_values = [
                float(row["actual_wz"])
                for row in evaluation_rows
            ]
            cross_values = [
                (
                    float(row["actual_vx"]) ** 2
                    + float(row["actual_vy"]) ** 2
                )
                ** 0.5
                for row in evaluation_rows
            ]
            mae_limit = 0.55
        else:
            primary_name = "stand"
            primary_command = 0.0
            primary_values = [
                (
                    float(row["actual_vx"]) ** 2
                    + float(row["actual_vy"]) ** 2
                )
                ** 0.5
                for row in evaluation_rows
            ]
            cross_values = [
                abs(float(row["actual_wz"]))
                for row in evaluation_rows
            ]
            mae_limit = 0.25

        primary_mean = sum(primary_values) / len(primary_values)
        primary_mae = (
            sum(
                abs(value - primary_command)
                for value in primary_values
            )
            / len(primary_values)
        )
        cross_mean = sum(cross_values) / len(cross_values)

        reset_count = sum(
            int(row["reset"])
            for row in phase_rows
        )
        minimum_height = min(
            float(row["base_height"])
            for row in phase_rows
        )
        mean_height = (
            sum(float(row["base_height"]) for row in phase_rows)
            / len(phase_rows)
        )

        if primary_command == 0:
            sign_ratio = 1.0
            behavior_pass = (
                primary_mean < 0.25
                and cross_mean < 0.40
            )
        else:
            sign_ratio = (
                sum(
                    1
                    for value in primary_values
                    if value * primary_command > 0
                )
                / len(primary_values)
            )
            behavior_pass = (
                sign_ratio >= 0.70
                and abs(primary_mean)
                >= 0.35 * abs(primary_command)
                and primary_mae <= mae_limit
            )

        height_pass = minimum_height >= initial_height - 0.12
        preliminary_pass = (
            behavior_pass
            and height_pass
            and reset_count == 0
        )

        summary_rows.append(
            {
                "phase_index": segment_index,
                "phase": phase,
                "primary_axis": primary_name,
                "command": primary_command,
                "actual_mean": primary_mean,
                "primary_mae": primary_mae,
                "sign_correct_ratio": sign_ratio,
                "cross_axis_mean_abs": cross_mean,
                "mean_height": mean_height,
                "minimum_height": minimum_height,
                "reset_count": reset_count,
                "preliminary_pass": int(preliminary_pass),
            }
        )

    with summary_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer_csv = csv.DictWriter(
            file,
            fieldnames=list(summary_rows[0].keys()),
        )
        writer_csv.writeheader()
        writer_csv.writerows(summary_rows)

    overall_pass = all(
        bool(row["preliminary_pass"])
        for row in summary_rows
    )

    checkpoint_sha256 = hashlib.sha256(
        checkpoint.read_bytes()
    ).hexdigest()

    metadata = {
        "task": args_cli.task,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha256,
        "seed": args_cli.seed,
        "step_dt": dt,
        "fps": fps,
        "segment_steps": args_cli.segment_steps,
        "total_steps": total_steps,
        "duration_s": total_steps * dt,
        "initial_height": initial_height,
        "scene_mean_max": max(scene_means),
        "scene_std_max": max(scene_stds),
        "preliminary_pass": overall_pass,
        "segments": [
            {
                "phase": phase,
                "command": list(command),
            }
            for phase, command in segments
        ],
    }

    metadata_path.write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    print()
    print("===== Round-2 deterministic acceptance =====")

    for row in summary_rows:
        print(
            f"{row['phase']}: "
            f"cmd={row['command']:+.3f} "
            f"actual={row['actual_mean']:+.3f} "
            f"mae={row['primary_mae']:.3f} "
            f"sign={row['sign_correct_ratio']:.2f} "
            f"cross={row['cross_axis_mean_abs']:.3f} "
            f"h_min={row['minimum_height']:.3f} "
            f"resets={row['reset_count']} "
            f"pass={row['preliminary_pass']}"
        )

    if overall_pass:
        print("PRELIMINARY_ACCEPTANCE_PASS")
    else:
        print("PRELIMINARY_ACCEPTANCE_REVIEW_REQUIRED")

    print("ACCEPTANCE_VIDEO_READY")
    print(f"VIDEO={video_path}")
    print(f"METRICS={metrics_path}")
    print(f"SUMMARY={summary_path}")
    print(f"METADATA={metadata_path}")


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
