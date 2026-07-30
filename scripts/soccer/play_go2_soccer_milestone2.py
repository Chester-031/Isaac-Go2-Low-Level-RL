"""Milestone-2 scripted Go2 soccer visualization."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher


SCRIPT_DIR = Path(__file__).resolve().parent
RSL_RL_SCRIPT_DIR = SCRIPT_DIR.parent / "rsl_rl"
sys.path.insert(0, str(RSL_RL_SCRIPT_DIR))

import cli_args  # noqa: E402


parser = argparse.ArgumentParser(
    description=(
        "Visualize a scripted soccer goal using the frozen Go2 "
        "low-level locomotion policy."
    )
)
parser.add_argument(
    "--result_dir",
    type=str,
    required=True,
)
parser.add_argument(
    "--max_steps",
    type=int,
    default=650,
)
parser.add_argument(
    "--render_every",
    type=int,
    default=2,
)
parser.add_argument(
    "--goal_hold_steps",
    type=int,
    default=50,
)
parser.add_argument(
    "--task",
    type=str,
    default="Isaac-Go2-Soccer-Milestone2-v0",
)
parser.add_argument(
    "--agent",
    type=str,
    default="rsl_rl_cfg_entry_point",
)
parser.add_argument("--seed", type=int, default=43)

cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)

args_cli = parser.parse_args()

args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

print("[M2_BOOT] app_launcher_returned", flush=True)


import gymnasium as gym
import imageio_ffmpeg
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from rsl_rl.runners import OnPolicyRunner

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg

import isaac_go2_low_level_rl.tasks.manager_based.soccer  # noqa: F401

from isaac_go2_low_level_rl.tasks.manager_based.soccer.soccer_scene_cfg import (
    BALL_RADIUS,
    FIELD_HALF_LENGTH,
    GOAL_BACK_X,
    GOAL_HALF_WIDTH,
)


print("[M2_BOOT] imports_complete", flush=True)


STATE_TURN = "TURN_TO_BALL"
STATE_APPROACH = "APPROACH_BALL"
STATE_ALIGN = "ALIGN_WITH_GOAL"
STATE_PUSH = "PUSH_TO_GOAL"
STATE_STOP = "STOP"


def normalize_frame(frame: object) -> np.ndarray:
    """Convert the Isaac renderer output to RGB uint8."""

    if isinstance(frame, (tuple, list)):
        if not frame:
            raise RuntimeError("Renderer returned an empty frame.")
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
            f"Expected RGB/RGBA data, received {array.shape}"
        )

    if array.dtype != np.uint8:
        array = array.astype(np.float32)
        if float(array.max()) <= 1.0:
            array *= 255.0
        array = np.clip(array, 0.0, 255.0).astype(
            np.uint8
        )

    return np.ascontiguousarray(array)


def load_font() -> ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    ):
        if os.path.isfile(candidate):
            return ImageFont.truetype(candidate, 20)

    return ImageFont.load_default()


def get_observations(env: RslRlVecEnvWrapper):
    result = env.get_observations()
    if isinstance(result, tuple):
        return result[0]
    return result


def wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_to_quaternion(
    yaw: float,
    *,
    device: torch.device,
) -> torch.Tensor:
    return torch.tensor(
        [
            math.cos(yaw / 2.0),
            0.0,
            0.0,
            math.sin(yaw / 2.0),
        ],
        dtype=torch.float32,
        device=device,
    )


def quaternion_to_yaw(quaternion: torch.Tensor) -> float:
    w, x, y, z = (
        float(value)
        for value in quaternion.detach().cpu().tolist()
    )

    sin_yaw = 2.0 * (w * z + x * y)
    cos_yaw = 1.0 - 2.0 * (y * y + z * z)

    return math.atan2(sin_yaw, cos_yaw)


def signed_command(
    error: float,
    *,
    minimum: float,
    maximum: float,
    gain: float,
) -> float:
    magnitude = min(
        maximum,
        max(minimum, gain * abs(error)),
    )
    return math.copysign(magnitude, error)


def run_with_cfg(env_cfg, agent_cfg) -> None:
    print("[M2_BOOT] run_with_cfg_entered", flush=True)
    if not args_cli.checkpoint:
        raise ValueError("--checkpoint is required.")

    if args_cli.max_steps <= 0:
        raise ValueError("--max_steps must be positive.")

    if args_cli.render_every <= 0:
        raise ValueError("--render_every must be positive.")

    checkpoint = Path(
        args_cli.checkpoint
    ).expanduser().resolve()

    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}"
        )

    result_dir = Path(args_cli.result_dir).resolve()
    result_dir.mkdir(parents=True, exist_ok=True)

    video_path = result_dir / "milestone2_goal_demo.mp4"
    trajectory_path = result_dir / "trajectory.csv"
    transitions_path = result_dir / "state_transitions.csv"
    summary_path = result_dir / "milestone2_summary.json"

    env_cfg.scene.num_envs = 1
    env_cfg.seed = args_cli.seed
    env_cfg.sim.device = args_cli.device
    env_cfg.log_dir = str(result_dir)

    agent_cfg = cli_args.update_rsl_rl_cfg(
        agent_cfg,
        args_cli,
    )

    print(
        "[M2_BOOT] creating_environment",
        flush=True,
    )

    raw_env = gym.make(
        args_cli.task,
        cfg=env_cfg,
        render_mode="rgb_array",
    )

    print(
        "[M2_BOOT] environment_created",
        flush=True,
    )

    env = RslRlVecEnvWrapper(
        raw_env,
        clip_actions=agent_cfg.clip_actions,
    )

    print(
        "[M2_BOOT] creating_runner",
        flush=True,
    )

    runner = OnPolicyRunner(
        env,
        agent_cfg.to_dict(),
        log_dir=None,
        device=agent_cfg.device,
    )

    print(
        f"[INFO] Loading frozen checkpoint: {checkpoint}",
        flush=True,
    )
    runner.load(str(checkpoint))

    print(
        "[M2_BOOT] checkpoint_loaded",
        flush=True,
    )

    policy = runner.get_inference_policy(
        device=env.unwrapped.device
    )

    try:
        policy_network = runner.alg.policy
    except AttributeError:
        policy_network = runner.alg.actor_critic

    base_env = env.unwrapped
    robot = base_env.scene["robot"]
    ball = base_env.scene["ball"]

    command_term = base_env.command_manager.get_term(
        "base_velocity"
    )

    command_device = command_term.vel_command_b.device
    command_dtype = command_term.vel_command_b.dtype

    dt = float(base_env.step_dt)
    control_fps = max(1, int(round(1.0 / dt)))
    video_fps = max(
        1,
        int(round(control_fps / args_cli.render_every)),
    )

    env_origin = base_env.scene.env_origins[0]
    device = env_origin.device

    def set_command(
        command: tuple[float, float, float],
    ) -> None:
        tensor = torch.tensor(
            command,
            dtype=command_dtype,
            device=command_device,
        )

        command_term.vel_command_b[:, :] = tensor
        command_term.time_left.fill_(1.0e6)
        command_term.is_heading_env.fill_(False)
        command_term.heading_target.zero_()

        standing = all(
            abs(value) < 1.0e-8
            for value in command
        )
        command_term.is_standing_env.fill_(standing)

    def set_initial_state() -> None:
        robot_pose = (
            robot.data.default_root_state[:, :7]
            .clone()
        )

        default_height = float(
            robot.data.default_root_state[0, 2]
            .detach()
            .cpu()
            .item()
        )

        robot_pose[0, :3] = env_origin + torch.tensor(
            [-1.30, -1.00, default_height],
            dtype=torch.float32,
            device=device,
        )
        robot_pose[0, 3:7] = yaw_to_quaternion(
            -1.10,
            device=device,
        )

        robot_velocity = torch.zeros(
            (1, 6),
            dtype=torch.float32,
            device=device,
        )

        ball_pose = torch.zeros(
            (1, 7),
            dtype=torch.float32,
            device=device,
        )
        ball_pose[0, :3] = env_origin + torch.tensor(
            [0.80, 0.35, BALL_RADIUS + 0.005],
            dtype=torch.float32,
            device=device,
        )
        ball_pose[0, 3] = 1.0

        ball_velocity = torch.zeros(
            (1, 6),
            dtype=torch.float32,
            device=device,
        )

        robot.write_root_pose_to_sim(robot_pose)
        robot.write_root_velocity_to_sim(robot_velocity)

        robot.write_joint_state_to_sim(
            robot.data.default_joint_pos.clone(),
            torch.zeros_like(robot.data.default_joint_vel),
        )

        ball.write_root_pose_to_sim(ball_pose)
        ball.write_root_velocity_to_sim(ball_velocity)

        base_env.scene.write_data_to_sim()
        base_env.sim.forward()

    set_initial_state()
    set_command((0.0, 0.0, 0.0))

    observations = get_observations(env)

    # Let the frozen policy stabilize at the manually selected pose.
    for _ in range(20):
        set_command((0.0, 0.0, 0.0))

        with torch.inference_mode():
            actions = policy(observations)
            observations, _, dones, _ = env.step(actions)
            policy_network.reset(dones)

    try:
        base_env.sim.set_camera_view(
            eye=(6.4, -6.2, 5.4),
            target=(2.0, 0.0, 0.25),
        )
    except Exception as error:
        print(
            f"[WARNING] Camera setup failed: {error}",
            flush=True,
        )

    for _ in range(12):
        base_env.sim.render()

    first_frame = normalize_frame(raw_env.render())
    frame_height, frame_width = first_frame.shape[:2]

    writer = imageio_ffmpeg.write_frames(
        str(video_path),
        (frame_width, frame_height),
        fps=video_fps,
        codec="libx264",
        quality=7,
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        macro_block_size=16,
        ffmpeg_log_level="warning",
    )
    writer.send(None)

    font = load_font()

    state = STATE_TURN
    state_start_step = 0
    goal_detected = False
    goal_step: int | None = None
    reset_count = 0

    trajectory_rows: list[dict[str, object]] = []
    transition_rows: list[dict[str, object]] = []
    scene_stds: list[float] = []

    minimum_robot_ball_distance = math.inf
    initial_ball_x: float | None = None

    print(
        f"[M2_PROGRESS] state={state}",
        flush=True,
    )

    def transition(
        new_state: str,
        *,
        step: int,
        reason: str,
    ) -> None:
        nonlocal state, state_start_step

        if new_state == state:
            return

        old_state = state
        state = new_state
        state_start_step = step

        transition_rows.append(
            {
                "step": step,
                "time_s": step * dt,
                "from_state": old_state,
                "to_state": new_state,
                "reason": reason,
            }
        )

        print(
            "[M2_PROGRESS] "
            f"step={step} "
            f"state={old_state}->{new_state} "
            f"reason={reason}",
            flush=True,
        )


    def positions_and_errors() -> dict[str, float]:
        """Return robot, ball, goal, and staging-point geometry."""

        robot_position = (
            robot.data.root_pos_w[0]
            .detach()
            .cpu()
            .numpy()
        )
        robot_quaternion = robot.data.root_quat_w[0]
        robot_yaw = quaternion_to_yaw(robot_quaternion)

        ball_position = (
            ball.data.root_pos_w[0]
            .detach()
            .cpu()
            .numpy()
        )
        ball_velocity = (
            ball.data.root_lin_vel_w[0]
            .detach()
            .cpu()
            .numpy()
        )

        robot_x = float(robot_position[0])
        robot_y = float(robot_position[1])
        ball_x = float(ball_position[0])
        ball_y = float(ball_position[1])

        goal_x = float(env_origin[0].item()) + GOAL_BACK_X
        goal_y = float(env_origin[1].item())

        ball_to_goal_x = goal_x - ball_x
        ball_to_goal_y = goal_y - ball_y
        ball_goal_distance = max(
            1.0e-6,
            math.hypot(
                ball_to_goal_x,
                ball_to_goal_y,
            ),
        )

        goal_direction_x = (
            ball_to_goal_x / ball_goal_distance
        )
        goal_direction_y = (
            ball_to_goal_y / ball_goal_distance
        )

        # Stand behind the ball along the ball-to-goal line.
        staging_offset = 0.68
        approach_target_x = (
            ball_x - staging_offset * goal_direction_x
        )
        approach_target_y = (
            ball_y - staging_offset * goal_direction_y
        )

        robot_to_ball_x = ball_x - robot_x
        robot_to_ball_y = ball_y - robot_y

        robot_to_approach_x = (
            approach_target_x - robot_x
        )
        robot_to_approach_y = (
            approach_target_y - robot_y
        )

        robot_ball_distance = math.hypot(
            robot_to_ball_x,
            robot_to_ball_y,
        )
        approach_distance = math.hypot(
            robot_to_approach_x,
            robot_to_approach_y,
        )

        ball_heading = math.atan2(
            robot_to_ball_y,
            robot_to_ball_x,
        )
        approach_heading = math.atan2(
            robot_to_approach_y,
            robot_to_approach_x,
        )
        push_heading = math.atan2(
            ball_to_goal_y,
            ball_to_goal_x,
        )

        ball_heading_error = wrap_angle(
            ball_heading - robot_yaw
        )
        approach_heading_error = wrap_angle(
            approach_heading - robot_yaw
        )
        push_heading_error = wrap_angle(
            push_heading - robot_yaw
        )

        cosine = math.cos(robot_yaw)
        sine = math.sin(robot_yaw)

        ball_body_x = (
            cosine * robot_to_ball_x
            + sine * robot_to_ball_y
        )
        ball_body_y = (
            -sine * robot_to_ball_x
            + cosine * robot_to_ball_y
        )

        approach_body_x = (
            cosine * robot_to_approach_x
            + sine * robot_to_approach_y
        )
        approach_body_y = (
            -sine * robot_to_approach_x
            + cosine * robot_to_approach_y
        )

        return {
            "robot_x": robot_x,
            "robot_y": robot_y,
            "robot_yaw": robot_yaw,
            "robot_height": float(robot_position[2]),
            "ball_x": ball_x,
            "ball_y": ball_y,
            "ball_z": float(ball_position[2]),
            "ball_speed_xy": math.hypot(
                float(ball_velocity[0]),
                float(ball_velocity[1]),
            ),
            "robot_ball_distance": robot_ball_distance,
            "ball_body_x": ball_body_x,
            "ball_body_y": ball_body_y,
            "ball_heading_error": ball_heading_error,
            "approach_target_x": approach_target_x,
            "approach_target_y": approach_target_y,
            "approach_distance": approach_distance,
            "approach_body_x": approach_body_x,
            "approach_body_y": approach_body_y,
            "approach_heading_error": (
                approach_heading_error
            ),
            "push_heading_error": push_heading_error,
            "goal_lateral_error": goal_y - ball_y,
            "ball_goal_distance": ball_goal_distance,
        }


    def choose_command(
        values: dict[str, float],
        *,
        step: int,
    ) -> tuple[float, float, float]:
        """Select a blended velocity command for the current state."""

        nonlocal state

        def clamp(
            value: float,
            lower: float,
            upper: float,
        ) -> float:
            return max(lower, min(upper, value))

        distance = values["robot_ball_distance"]
        ball_body_x = values["ball_body_x"]
        ball_body_y = values["ball_body_y"]

        approach_distance = values["approach_distance"]
        approach_body_x = values["approach_body_x"]
        approach_body_y = values["approach_body_y"]
        approach_heading_error = values[
            "approach_heading_error"
        ]

        push_heading_error = values[
            "push_heading_error"
        ]

        if state == STATE_TURN:
            # M2_TURN_ANTI_DEADLOCK_V3
            #
            # The low-level locomotion policy does not need to settle
            # to a very small heading error before beginning approach.
            # Use proportional turning, allow slow blended motion, and
            # impose a finite transition horizon.

            heading_error = approach_heading_error

            yaw_command = clamp(
                0.90 * heading_error,
                -0.45,
                0.45,
            )

            lateral_command = clamp(
                0.20 * approach_body_y,
                -0.08,
                0.08,
            )

            if abs(heading_error) > 1.10:
                forward_command = 0.0
            elif abs(heading_error) > 0.65:
                forward_command = 0.06
            else:
                forward_command = 0.12

            heading_ready = abs(heading_error) <= 0.45
            turn_timeout = step >= 120

            if heading_ready or turn_timeout:
                transition(
                    STATE_APPROACH,
                    step=step,
                    reason=(
                        "staging_heading_ready"
                        if heading_ready
                        else "turn_phase_timeout"
                    ),
                )

                # Do not insert a full stop at the state boundary.
                return (
                    max(forward_command, 0.10),
                    lateral_command,
                    yaw_command,
                )

            return (
                forward_command,
                lateral_command,
                yaw_command,
            )

        if state == STATE_APPROACH:
            # The target is behind the ball, not the ball centre.
            if (
                approach_distance <= 0.28
                and 0.32 <= ball_body_x <= 0.95
            ):
                transition(
                    STATE_ALIGN,
                    step=step,
                    reason="staging_point_reached",
                )
                return (0.0, 0.0, 0.0)

            yaw_command = clamp(
                1.15 * approach_heading_error,
                -0.55,
                0.55,
            )

            lateral_command = clamp(
                0.65 * approach_body_y,
                -0.22,
                0.22,
            )

            if approach_body_x <= 0.0:
                forward_command = 0.0
            else:
                forward_command = clamp(
                    0.18 + 0.18 * approach_distance,
                    0.18,
                    0.48,
                )

            # Keep moving while turning instead of rotating in place.
            if abs(approach_heading_error) > 1.10:
                forward_command = min(
                    forward_command,
                    0.10,
                )
            elif abs(approach_heading_error) > 0.65:
                forward_command = min(
                    forward_command,
                    0.22,
                )

            # Avoid striking the ball before reaching its rear side.
            if distance < 0.50:
                forward_command = min(
                    forward_command,
                    0.14,
                )

            return (
                forward_command,
                lateral_command,
                yaw_command,
            )

        if state == STATE_ALIGN:
            # If the staging point has moved away, reacquire it.
            if approach_distance > 0.48:
                transition(
                    STATE_APPROACH,
                    step=step,
                    reason="staging_point_moved",
                )
                return (0.0, 0.0, 0.0)

            if (
                abs(push_heading_error) <= 0.10
                and abs(ball_body_y) <= 0.10
                and 0.35 <= ball_body_x <= 0.78
            ):
                transition(
                    STATE_PUSH,
                    step=step,
                    reason="ball_goal_alignment_ready",
                )
                return (0.0, 0.0, 0.0)

            distance_error = ball_body_x - 0.56

            forward_command = clamp(
                0.75 * distance_error,
                -0.10,
                0.20,
            )
            lateral_command = clamp(
                0.55 * ball_body_y,
                -0.12,
                0.12,
            )
            yaw_command = clamp(
                1.35 * push_heading_error,
                -0.42,
                0.42,
            )

            return (
                forward_command,
                lateral_command,
                yaw_command,
            )

        if state == STATE_PUSH:
            # Only abandon the push when the ball is truly far away
            # or has passed behind the robot.
            if distance > 1.55 or ball_body_x < -0.15:
                transition(
                    STATE_APPROACH,
                    step=step,
                    reason="ball_reacquisition_required",
                )
                return (0.0, 0.0, 0.0)

            if distance > 0.82:
                forward_command = 0.50
            elif distance < 0.34:
                forward_command = 0.32
            else:
                forward_command = 0.42

            # Never replace forward motion with pure lateral motion.
            lateral_command = clamp(
                0.25 * ball_body_y,
                -0.08,
                0.08,
            )
            yaw_command = clamp(
                1.10 * push_heading_error,
                -0.30,
                0.30,
            )

            if abs(push_heading_error) > 0.45:
                forward_command = min(
                    forward_command,
                    0.24,
                )

            return (
                forward_command,
                lateral_command,
                yaw_command,
            )

        return (0.0, 0.0, 0.0)

    try:
        for step in range(args_cli.max_steps):
            values_before = positions_and_errors()

            command = choose_command(
                values_before,
                step=step,
            )
            set_command(command)

            observations = get_observations(env)

            with torch.inference_mode():
                actions = policy(observations)
                observations, rewards, dones, _ = env.step(
                    actions
                )
                policy_network.reset(dones)

            values = positions_and_errors()

            if initial_ball_x is None:
                initial_ball_x = values["ball_x"]

            minimum_robot_ball_distance = min(
                minimum_robot_ball_distance,
                values["robot_ball_distance"],
            )

            done_value = bool(
                dones[0].detach().cpu().item()
            )
            reset_count += int(done_value)

            goal_line_x = (
                float(env_origin[0].item())
                + FIELD_HALF_LENGTH
                + 0.02
            )

            inside_goal_width = (
                abs(
                    values["ball_y"]
                    - float(env_origin[1].item())
                )
                <= GOAL_HALF_WIDTH - 0.03
            )

            if (
                not goal_detected
                and values["ball_x"] >= goal_line_x
                and inside_goal_width
            ):
                goal_detected = True
                goal_step = step

                transition(
                    STATE_STOP,
                    step=step,
                    reason="GOAL_DETECTED",
                )

                print(
                    "[M2_PROGRESS] "
                    f"GOAL_DETECTED step={step} "
                    f"ball_x={values['ball_x']:.3f} "
                    f"ball_y={values['ball_y']:.3f}",
                    flush=True,
                )

            trajectory_rows.append(
                {
                    "step": step,
                    "time_s": step * dt,
                    "state": state,
                    "cmd_vx": command[0],
                    "cmd_vy": command[1],
                    "cmd_wz": command[2],
                    **values,
                    "reward": float(
                        rewards[0].detach().cpu().item()
                    ),
                    "reset": int(done_value),
                    "goal_detected": int(goal_detected),
                }
            )

            # M2_RUNTIME_TELEMETRY_V2
            if step % 50 == 0:
                print(
                    "[M2_PROGRESS] "
                    f"step={step} "
                    f"state={state} "
                    f"robot_ball={values['robot_ball_distance']:.2f} "
                    f"staging={values['approach_distance']:.2f} "
                    f"ball_goal={values['ball_goal_distance']:.2f} "
                    f"ball_speed={values['ball_speed_xy']:.2f} "
                    f"ball=({values['ball_x']:.2f},"
                    f"{values['ball_y']:.2f})",
                    flush=True,
                )

            if step % args_cli.render_every == 0:
                frame = normalize_frame(raw_env.render())
                scene_stds.append(float(frame.std()))

                image = Image.fromarray(frame)
                draw = ImageDraw.Draw(image)

                draw.rectangle(
                    (0, 0, frame_width, 138),
                    fill=(0, 0, 0),
                )

                lines = (
                    (
                        f"Milestone 2 | state={state} | "
                        f"step={step}/{args_cli.max_steps}"
                    ),
                    (
                        "command [vx vy wz] = "
                        f"[{command[0]:+.2f} "
                        f"{command[1]:+.2f} "
                        f"{command[2]:+.2f}]"
                    ),
                    (
                        "robot-ball distance="
                        f"{values['robot_ball_distance']:.2f} m | "
                        "ball-goal distance="
                        f"{values['ball_goal_distance']:.2f} m"
                    ),
                    (
                        "ball="
                        f"({values['ball_x']:.2f}, "
                        f"{values['ball_y']:.2f}) | "
                        f"GOAL_DETECTED={int(goal_detected)} | "
                        f"resets={reset_count}"
                    ),
                )

                for line_index, line in enumerate(lines):
                    draw.text(
                        (14, 8 + line_index * 31),
                        line,
                        font=font,
                        fill=(255, 255, 255),
                    )

                encoded = np.ascontiguousarray(
                    np.asarray(image),
                    dtype=np.uint8,
                )
                writer.send(encoded.tobytes())

            if (
                goal_detected
                and goal_step is not None
                and step - goal_step
                >= args_cli.goal_hold_steps
            ):
                break

    finally:
        writer.close()
        env.close()

    if not trajectory_rows:
        raise RuntimeError(
            "No Milestone-2 trajectory samples recorded."
        )

    if max(scene_stds, default=0.0) < 2.0:
        raise RuntimeError(
            "RENDER_VALIDATION_FAILED: "
            "scene has insufficient pixel variation."
        )

    with trajectory_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer_csv = csv.DictWriter(
            file,
            fieldnames=list(trajectory_rows[0].keys()),
        )
        writer_csv.writeheader()
        writer_csv.writerows(trajectory_rows)

    with transitions_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        fieldnames = (
            "step",
            "time_s",
            "from_state",
            "to_state",
            "reason",
        )
        writer_csv = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer_csv.writeheader()
        writer_csv.writerows(transition_rows)

    final_ball_x = trajectory_rows[-1]["ball_x"]
    ball_displacement_x = (
        float(final_ball_x)
        - float(initial_ball_x)
    )

    checkpoint_sha256 = hashlib.sha256(
        checkpoint.read_bytes()
    ).hexdigest()

    overall_pass = (
        goal_detected
        and reset_count == 0
        and minimum_robot_ball_distance < 0.60
        and ball_displacement_x > 1.0
    )

    summary = {
        "task": args_cli.task,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha256,
        "goal_detected": goal_detected,
        "goal_step": goal_step,
        "reset_count": reset_count,
        "minimum_robot_ball_distance": (
            minimum_robot_ball_distance
        ),
        "ball_displacement_x": ball_displacement_x,
        "steps_recorded": len(trajectory_rows),
        "duration_s": len(trajectory_rows) * dt,
        "render_every": args_cli.render_every,
        "video_fps": video_fps,
        "overall_pass": overall_pass,
        "video": str(video_path),
        "trajectory": str(trajectory_path),
        "transitions": str(transitions_path),
    }

    summary_path.write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    print()
    print("===== Milestone-2 visualization result =====")
    print(json.dumps(summary, indent=2))
    print(f"VIDEO={video_path}")
    print(f"TRAJECTORY={trajectory_path}")
    print(f"TRANSITIONS={transitions_path}")
    print(f"SUMMARY={summary_path}")

    if overall_pass:
        print("MILESTONE2_VISUALIZATION_READY")
    else:
        print("MILESTONE2_REVIEW_REQUIRED")
        raise SystemExit(2)



def main() -> None:
    """Load registered configs directly and run Milestone 2."""

    print(
        "[M2_BOOT] direct_config_load_started",
        flush=True,
    )

    agent_entry_point = (
        args_cli.agent
        if args_cli.agent
        else "rsl_rl_cfg_entry_point"
    )

    print(
        "[M2_BOOT] "
        f"task={args_cli.task} "
        f"agent_entry={agent_entry_point}",
        flush=True,
    )

    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=1,
    )

    print(
        "[M2_BOOT] environment_config_loaded "
        f"type={type(env_cfg).__module__}."
        f"{type(env_cfg).__name__}",
        flush=True,
    )

    agent_cfg = load_cfg_from_registry(
        args_cli.task,
        agent_entry_point,
    )

    print(
        "[M2_BOOT] agent_config_loaded "
        f"type={type(agent_cfg).__module__}."
        f"{type(agent_cfg).__name__}",
        flush=True,
    )

    run_with_cfg(env_cfg, agent_cfg)


if __name__ == "__main__":
    print("[M2_BOOT] entrypoint_entered", flush=True)

    try:
        main()
        print("[M2_BOOT] main_returned", flush=True)

    except SystemExit as error:
        print(
            "[M2_FATAL] "
            f"SystemExit code={error.code!r}",
            flush=True,
        )
        raise

    except BaseException as error:
        import traceback

        print(
            "[M2_FATAL] "
            f"{type(error).__name__}: {error}",
            flush=True,
        )
        traceback.print_exc()
        raise

    finally:
        print(
            "[M2_BOOT] closing_simulation_app",
            flush=True,
        )
        simulation_app.close()
