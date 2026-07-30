"""Validate simultaneous vx, vy, and wz commands using the frozen Go2 policy."""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from pathlib import Path
from statistics import mean

from isaaclab.app import AppLauncher


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Go2 combined velocity-command acceptance test."
    )
    parser.add_argument(
        "--task",
        type=str,
        default="Isaac-Go2-Low-Level-Round2-v0",
    )
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--result_dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=43)

    AppLauncher.add_app_launcher_args(parser)
    return parser


parser = build_parser()
args_cli = parser.parse_args()

# Rendering is mandatory because a failed validation must still produce video.
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

print("[COMBO_BOOT] app_launcher_returned", flush=True)

import gymnasium as gym
import torch

import isaac_go2_low_level_rl.tasks  # noqa: F401

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils.parse_cfg import (
    load_cfg_from_registry,
    parse_env_cfg,
)
from rsl_rl.runners import OnPolicyRunner


PHASES = (
    {
        "name": "stand",
        "command": (0.0, 0.0, 0.0),
        "steps": 40,
    },
    {
        "name": "forward_left_arc",
        "command": (0.35, 0.0, 0.35),
        "steps": 100,
    },
    {
        "name": "forward_right_arc",
        "command": (0.35, 0.0, -0.35),
        "steps": 100,
    },
    {
        "name": "diagonal_left_turn",
        "command": (0.30, 0.15, 0.25),
        "steps": 100,
    },
    {
        "name": "diagonal_right_turn",
        "command": (0.30, -0.15, -0.25),
        "steps": 100,
    },
    {
        "name": "stop",
        "command": (0.0, 0.0, 0.0),
        "steps": 40,
    },
)

TOTAL_STEPS = sum(int(phase["steps"]) for phase in PHASES)
AXIS_NAMES = ("vx", "vy", "wz")


def instantiate_cfg(value):
    """Instantiate registry config classes while accepting existing instances."""
    return value() if isinstance(value, type) else value


def extract_observation(value):
    """Normalize supported RSL-RL observation return forms."""
    if isinstance(value, tuple):
        return value[0]
    return value


def get_command_tensor(base_env) -> torch.Tensor:
    """Find the writable three-axis tensor of the velocity command term."""
    manager = base_env.command_manager

    if hasattr(manager, "get_term"):
        term = manager.get_term("base_velocity")
    elif hasattr(manager, "_terms"):
        term = manager._terms["base_velocity"]
    else:
        raise RuntimeError(
            "Cannot access the base_velocity command term."
        )

    candidate_names = (
        "vel_command_b",
        "command",
        "_command",
        "command_b",
    )

    for name in candidate_names:
        value = getattr(term, name, None)

        if (
            torch.is_tensor(value)
            and value.ndim == 2
            and value.shape[1] >= 3
        ):
            print(
                f"[COMBO_BOOT] command_tensor={name} "
                f"shape={tuple(value.shape)}",
                flush=True,
            )
            return value

    available = sorted(
        name
        for name in dir(term)
        if "command" in name.lower()
    )

    raise RuntimeError(
        "No writable velocity command tensor found. "
        f"Command-related attributes: {available}"
    )


def set_command(
    command_tensor: torch.Tensor,
    command: tuple[float, float, float],
) -> None:
    command_tensor[:, :3] = torch.tensor(
        command,
        device=command_tensor.device,
        dtype=command_tensor.dtype,
    )


def get_body_velocity(robot) -> tuple[float, float, float]:
    """Read body-frame planar linear velocity and yaw rate."""
    linear = None
    angular = None

    for name in (
        "root_lin_vel_b",
        "root_com_lin_vel_b",
        "root_link_lin_vel_b",
    ):
        value = getattr(robot.data, name, None)
        if torch.is_tensor(value):
            linear = value
            break

    for name in (
        "root_ang_vel_b",
        "root_com_ang_vel_b",
        "root_link_ang_vel_b",
    ):
        value = getattr(robot.data, name, None)
        if torch.is_tensor(value):
            angular = value
            break

    if linear is None or angular is None:
        raise RuntimeError(
            "Body-frame velocity tensors were not found."
        )

    return (
        float(linear[0, 0].item()),
        float(linear[0, 1].item()),
        float(angular[0, 2].item()),
    )


def normalize_step_result(result):
    """Support the RSL-RL four-value and Gymnasium five-value APIs."""
    if not isinstance(result, tuple):
        raise RuntimeError(
            f"Unexpected env.step result: {type(result)}"
        )

    if len(result) == 4:
        obs, reward, dones, infos = result
        return obs, reward, dones, infos

    if len(result) == 5:
        obs, reward, terminated, truncated, infos = result
        dones = torch.logical_or(terminated, truncated)
        return obs, reward, dones, infos

    raise RuntimeError(
        f"Unexpected env.step tuple length: {len(result)}"
    )


def sign_correct_ratio(
    values: list[float],
    command: float,
) -> float:
    if abs(command) < 1.0e-8:
        return 1.0

    correct = sum(
        1
        for value in values
        if value * command > 0.0
    )

    return correct / max(1, len(values))


def main() -> None:
    result_dir = Path(args_cli.result_dir).resolve()
    raw_video_dir = result_dir / "raw_video"

    result_dir.mkdir(parents=True, exist_ok=True)
    raw_video_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = Path(args_cli.checkpoint).resolve()

    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}"
        )

    torch.manual_seed(args_cli.seed)

    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=1,
    )

    # Acceptance should use deterministic observations.
    try:
        env_cfg.observations.policy.enable_corruption = False
    except AttributeError:
        pass

    agent_cfg = instantiate_cfg(
        load_cfg_from_registry(
            args_cli.task,
            "rsl_rl_cfg_entry_point",
        )
    )

    agent_cfg.device = args_cli.device

    print(
        f"[COMBO_BOOT] task={args_cli.task}",
        flush=True,
    )
    print(
        f"[COMBO_BOOT] checkpoint={checkpoint}",
        flush=True,
    )
    print(
        f"[COMBO_BOOT] total_steps={TOTAL_STEPS}",
        flush=True,
    )

    gym_env = gym.make(
        args_cli.task,
        cfg=env_cfg,
        render_mode="rgb_array",
    )

    gym_env = gym.wrappers.RecordVideo(
        gym_env,
        video_folder=str(raw_video_dir),
        episode_trigger=lambda episode_id: episode_id == 0,
        video_length=TOTAL_STEPS,
        name_prefix="go2_combined_commands",
        disable_logger=True,
    )

    env = RslRlVecEnvWrapper(
        gym_env,
        clip_actions=agent_cfg.clip_actions,
    )

    print("[COMBO_BOOT] environment_created", flush=True)

    runner = OnPolicyRunner(
        env,
        agent_cfg.to_dict(),
        log_dir=None,
        device=agent_cfg.device,
    )

    runner.load(
        str(checkpoint),
        load_optimizer=False,
    )

    policy = runner.get_inference_policy(
        device=env.device,
    )

    print("[COMBO_BOOT] checkpoint_loaded", flush=True)

    base_env = env.unwrapped
    robot = base_env.scene["robot"]
    command_tensor = get_command_tensor(base_env)

    reset_result = env.reset()
    obs = extract_observation(reset_result)

    trajectory_rows: list[dict[str, object]] = []
    reset_count = 0
    global_step = 0

    with torch.inference_mode():
        for phase_index, phase in enumerate(PHASES):
            phase_name = str(phase["name"])
            command = tuple(float(x) for x in phase["command"])
            phase_steps = int(phase["steps"])

            print(
                "[COMBO_PHASE] "
                f"index={phase_index + 1}/{len(PHASES)} "
                f"name={phase_name} "
                f"command={command} "
                f"steps={phase_steps}",
                flush=True,
            )

            for phase_step in range(phase_steps):
                set_command(command_tensor, command)

                actions = policy(obs)
                step_result = env.step(actions)

                obs, reward, dones, _ = normalize_step_result(
                    step_result
                )

                obs = extract_observation(obs)

                actual_vx, actual_vy, actual_wz = (
                    get_body_velocity(robot)
                )

                if torch.is_tensor(dones):
                    step_resets = int(
                        dones.to(dtype=torch.int32).sum().item()
                    )
                else:
                    step_resets = int(bool(dones))

                reset_count += step_resets

                trajectory_rows.append(
                    {
                        "global_step": global_step,
                        "phase_index": phase_index,
                        "phase_step": phase_step,
                        "phase": phase_name,
                        "cmd_vx": command[0],
                        "cmd_vy": command[1],
                        "cmd_wz": command[2],
                        "actual_vx": actual_vx,
                        "actual_vy": actual_vy,
                        "actual_wz": actual_wz,
                        "reward": (
                            float(reward[0].item())
                            if torch.is_tensor(reward)
                            else float(reward)
                        ),
                        "resets": step_resets,
                    }
                )

                if global_step % 40 == 0:
                    print(
                        "[COMBO_PROGRESS] "
                        f"step={global_step}/{TOTAL_STEPS} "
                        f"phase={phase_name} "
                        f"cmd=({command[0]:+.2f},"
                        f"{command[1]:+.2f},"
                        f"{command[2]:+.2f}) "
                        f"actual=({actual_vx:+.2f},"
                        f"{actual_vy:+.2f},"
                        f"{actual_wz:+.2f}) "
                        f"resets={reset_count}",
                        flush=True,
                    )

                global_step += 1

    env.close()

    trajectory_path = result_dir / "combined_trajectory.csv"

    with trajectory_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(trajectory_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(trajectory_rows)

    phase_summaries: list[dict[str, object]] = []
    overall_pass = reset_count == 0

    for phase_index, phase in enumerate(PHASES):
        phase_rows = [
            row
            for row in trajectory_rows
            if int(row["phase_index"]) == phase_index
        ]

        # Discard initial command-switch transient.
        settled_rows = phase_rows[min(20, len(phase_rows) // 4):]

        command = tuple(float(x) for x in phase["command"])

        actual_by_axis = {
            "vx": [
                float(row["actual_vx"])
                for row in settled_rows
            ],
            "vy": [
                float(row["actual_vy"])
                for row in settled_rows
            ],
            "wz": [
                float(row["actual_wz"])
                for row in settled_rows
            ],
        }

        axis_results: dict[str, dict[str, object]] = {}
        phase_pass = True

        for axis_index, axis_name in enumerate(AXIS_NAMES):
            command_value = command[axis_index]
            values = actual_by_axis[axis_name]

            actual_mean = mean(values)
            mae = mean(
                abs(value - command_value)
                for value in values
            )

            ratio = sign_correct_ratio(
                values,
                command_value,
            )

            if abs(command_value) >= 0.05:
                axis_pass = (
                    actual_mean * command_value > 0.0
                    and ratio >= 0.60
                    and abs(actual_mean) >= 0.035
                )
            else:
                limit = 0.30 if axis_name != "wz" else 0.45
                axis_pass = abs(actual_mean) <= limit

            phase_pass = phase_pass and axis_pass

            axis_results[axis_name] = {
                "command": command_value,
                "actual_mean": actual_mean,
                "mae": mae,
                "sign_correct_ratio": ratio,
                "pass": axis_pass,
            }

        # Stand/stop should not exhibit large residual movement.
        if phase["name"] in {"stand", "stop"}:
            settled_speed = mean(
                math.sqrt(
                    float(row["actual_vx"]) ** 2
                    + float(row["actual_vy"]) ** 2
                )
                for row in settled_rows
            )

            stand_pass = settled_speed <= 0.30
            phase_pass = phase_pass and stand_pass
        else:
            settled_speed = None
            stand_pass = None

        phase_summary = {
            "phase": phase["name"],
            "command": command,
            "axis_results": axis_results,
            "settled_planar_speed": settled_speed,
            "stand_pass": stand_pass,
            "pass": phase_pass,
        }

        phase_summaries.append(phase_summary)
        overall_pass = overall_pass and phase_pass

    mp4_candidates = sorted(
        raw_video_dir.glob("*.mp4"),
        key=lambda path: path.stat().st_mtime,
    )

    final_video = result_dir / "combined_commands.mp4"

    if mp4_candidates:
        shutil.copy2(
            mp4_candidates[-1],
            final_video,
        )

    video_ready = (
        final_video.is_file()
        and final_video.stat().st_size >= 100_000
    )

    overall_pass = overall_pass and video_ready

    summary = {
        "task": args_cli.task,
        "checkpoint": str(checkpoint),
        "total_steps": TOTAL_STEPS,
        "reset_count": reset_count,
        "video_ready": video_ready,
        "video": str(final_video),
        "trajectory": str(trajectory_path),
        "phase_summaries": phase_summaries,
        "overall_pass": overall_pass,
    }

    summary_path = result_dir / "combined_summary.json"

    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print()
    print("===== Combined command summary =====")

    for phase in phase_summaries:
        print(
            f"phase={phase['phase']} "
            f"pass={int(bool(phase['pass']))}"
        )

        for axis_name in AXIS_NAMES:
            axis = phase["axis_results"][axis_name]

            print(
                f"  {axis_name}: "
                f"cmd={axis['command']:+.3f} "
                f"mean={axis['actual_mean']:+.3f} "
                f"mae={axis['mae']:.3f} "
                f"sign_ratio={axis['sign_correct_ratio']:.3f} "
                f"pass={int(bool(axis['pass']))}"
            )

    print()
    print(f"reset_count={reset_count}")
    print(f"video_ready={int(video_ready)}")
    print(f"VIDEO={final_video}")
    print(f"SUMMARY={summary_path}")
    print(f"TRAJECTORY={trajectory_path}")

    if overall_pass:
        (result_dir / "COMBINED_COMMANDS_OK").touch()

        print("COMBINED_COMMAND_ACCEPTANCE_PASS")
        print("HIGH_LEVEL_PPO_GATE_OPEN")
    else:
        (result_dir / "COMBINED_COMMANDS_REVIEW").touch()

        print("COMBINED_COMMAND_ACCEPTANCE_REVIEW_REQUIRED")

    print("COMBINED_COMMAND_VIDEO_READY")


try:
    main()
except BaseException as error:
    print(
        f"[COMBO_FATAL] {type(error).__name__}: {error}",
        flush=True,
    )
    raise
finally:
    print("[COMBO_BOOT] closing_simulation_app", flush=True)
    simulation_app.close()
