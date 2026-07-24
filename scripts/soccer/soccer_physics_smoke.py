"""Fast, non-rendering soccer-ball physics smoke tests."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(
    description="Run fast soccer field physics smoke tests."
)
parser.add_argument(
    "--output_dir",
    type=str,
    required=True,
)
AppLauncher.add_app_launcher_args(parser)

args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import torch

import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveScene

from isaac_go2_low_level_rl.tasks.manager_based.soccer.soccer_scene_cfg import (
    BALL_RADIUS,
    FIELD_HALF_LENGTH,
    FIELD_HALF_WIDTH,
    GOAL_BACK_X,
    GOAL_HALF_WIDTH,
    SoccerPhysicsSceneCfg,
)


PHYSICS_DT = 1.0 / 120.0
SETTLE_STEPS = 12


def mean(values: list[float]) -> float:
    if not values:
        raise ValueError("Cannot average an empty sequence.")
    return sum(values) / len(values)


def main() -> None:
    output_dir = Path(args_cli.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    samples_path = output_dir / "physics_samples.csv"
    summary_path = output_dir / "physics_summary.json"
    summary_csv_path = output_dir / "physics_summary.csv"

    sim_cfg = sim_utils.SimulationCfg(
        device=args_cli.device,
        dt=PHYSICS_DT,
        render_interval=4,
        use_fabric=True,
        physx=sim_utils.PhysxCfg(
            solver_type=1,
            min_position_iteration_count=1,
            max_position_iteration_count=32,
            min_velocity_iteration_count=0,
            max_velocity_iteration_count=8,
            enable_ccd=True,
            bounce_threshold_velocity=0.20,
            friction_offset_threshold=0.01,
            friction_correlation_distance=0.00625,
        ),
    )

    sim = sim_utils.SimulationContext(sim_cfg)

    scene_cfg = SoccerPhysicsSceneCfg(
        num_envs=1,
        env_spacing=12.0,
        replicate_physics=False,
    )
    scene = InteractiveScene(scene_cfg)

    sim.reset()
    scene.reset()

    sim_dt = sim.get_physics_dt()
    scene.update(sim_dt)

    ball = scene["ball"]
    device = scene.device

    all_samples: list[dict[str, object]] = []
    results: list[dict[str, object]] = []

    def write_ball_pose(
        position: tuple[float, float, float],
    ) -> None:
        pose = torch.tensor(
            [[
                position[0],
                position[1],
                position[2],
                1.0,
                0.0,
                0.0,
                0.0,
            ]],
            dtype=torch.float32,
            device=device,
        )
        ball.write_root_pose_to_sim(pose)

    def write_ball_velocity(
        velocity: tuple[float, float, float],
    ) -> None:
        root_velocity = torch.tensor(
            [[
                velocity[0],
                velocity[1],
                velocity[2],
                0.0,
                0.0,
                0.0,
            ]],
            dtype=torch.float32,
            device=device,
        )
        ball.write_root_velocity_to_sim(root_velocity)

    def reset_ball(
        position: tuple[float, float, float],
        velocity: tuple[float, float, float],
    ) -> None:
        write_ball_pose(position)
        write_ball_velocity((0.0, 0.0, 0.0))
        scene.reset()
        scene.write_data_to_sim()

        for _ in range(SETTLE_STEPS):
            sim.step(render=False)
            scene.update(sim_dt)

        write_ball_velocity(velocity)
        scene.reset()
        scene.write_data_to_sim()

    def run_test(
        test_name: str,
        *,
        position: tuple[float, float, float],
        velocity: tuple[float, float, float],
        steps: int,
    ) -> list[dict[str, float]]:
        reset_ball(position, velocity)

        test_samples: list[dict[str, float]] = []

        for step in range(steps):
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(sim_dt)

            pos = (
                ball.data.root_pos_w[0]
                .detach()
                .cpu()
                .tolist()
            )
            lin_vel = (
                ball.data.root_lin_vel_w[0]
                .detach()
                .cpu()
                .tolist()
            )

            speed_xy = math.hypot(lin_vel[0], lin_vel[1])

            sample = {
                "step": float(step),
                "time_s": (step + 1) * sim_dt,
                "x": float(pos[0]),
                "y": float(pos[1]),
                "z": float(pos[2]),
                "vx": float(lin_vel[0]),
                "vy": float(lin_vel[1]),
                "vz": float(lin_vel[2]),
                "speed_xy": float(speed_xy),
            }

            test_samples.append(sample)

            all_samples.append(
                {
                    "test": test_name,
                    **sample,
                }
            )

        return test_samples

    ball_z = BALL_RADIUS + 0.005

    # Test 1: the ball must roll and gradually lose speed.
    rolling = run_test(
        "rolling_deceleration",
        position=(-2.5, 0.0, ball_z),
        velocity=(2.0, 0.0, 0.0),
        steps=300,
    )

    rolling_start_speed = mean(
        [row["speed_xy"] for row in rolling[:10]]
    )
    rolling_end_speed = mean(
        [row["speed_xy"] for row in rolling[-30:]]
    )
    rolling_displacement = (
        rolling[-1]["x"] - rolling[0]["x"]
    )
    rolling_cross_drift = max(
        abs(row["y"])
        for row in rolling
    )

    rolling_pass = (
        rolling_displacement > 1.0
        and rolling_end_speed < 0.95 * rolling_start_speed
        and rolling_cross_drift < 0.30
    )

    results.append(
        {
            "test": "rolling_deceleration",
            "passed": rolling_pass,
            "start_speed": rolling_start_speed,
            "end_speed": rolling_end_speed,
            "speed_ratio": (
                rolling_end_speed / rolling_start_speed
            ),
            "x_displacement": rolling_displacement,
            "max_abs_y": rolling_cross_drift,
        }
    )

    # Test 2: the positive-y side wall must contain the ball.
    side_wall = run_test(
        "side_wall_collision",
        position=(0.0, 1.6, ball_z),
        velocity=(0.0, 4.0, 0.0),
        steps=120,
    )

    side_max_y = max(row["y"] for row in side_wall)
    side_min_vy = min(row["vy"] for row in side_wall)
    side_final_vy = side_wall[-1]["vy"]

    side_wall_pass = (
        side_max_y < FIELD_HALF_WIDTH + 0.05
        and (
            side_min_vy < -0.05
            or abs(side_final_vy) < 0.50
        )
    )

    results.append(
        {
            "test": "side_wall_collision",
            "passed": side_wall_pass,
            "max_y": side_max_y,
            "minimum_vy": side_min_vy,
            "final_vy": side_final_vy,
        }
    )

    # Test 3: a centered shot must enter the goal opening.
    goal_opening = run_test(
        "goal_opening",
        position=(3.0, 0.0, ball_z),
        velocity=(3.0, 0.0, 0.0),
        steps=120,
    )

    goal_max_x = max(row["x"] for row in goal_opening)
    goal_max_abs_y = max(
        abs(row["y"])
        for row in goal_opening
    )

    goal_opening_pass = (
        goal_max_x > FIELD_HALF_LENGTH + 0.10
        and goal_max_x < GOAL_BACK_X + 0.18
        and goal_max_abs_y < GOAL_HALF_WIDTH
    )

    results.append(
        {
            "test": "goal_opening",
            "passed": goal_opening_pass,
            "max_x": goal_max_x,
            "max_abs_y": goal_max_abs_y,
            "goal_line_x": FIELD_HALF_LENGTH,
            "goal_back_x": GOAL_BACK_X,
        }
    )

    # Test 4: outside the opening, the end wall must block the ball.
    blocked_end_wall = run_test(
        "end_wall_block",
        position=(3.0, 1.40, ball_z),
        velocity=(3.0, 0.0, 0.0),
        steps=120,
    )

    blocked_max_x = max(
        row["x"]
        for row in blocked_end_wall
    )
    blocked_min_vx = min(
        row["vx"]
        for row in blocked_end_wall
    )
    blocked_final_vx = blocked_end_wall[-1]["vx"]

    end_wall_pass = (
        blocked_max_x < FIELD_HALF_LENGTH + 0.08
        and (
            blocked_min_vx < -0.05
            or abs(blocked_final_vx) < 0.50
        )
    )

    results.append(
        {
            "test": "end_wall_block",
            "passed": end_wall_pass,
            "max_x": blocked_max_x,
            "minimum_vx": blocked_min_vx,
            "final_vx": blocked_final_vx,
        }
    )

    with samples_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(all_samples[0].keys()),
        )
        writer.writeheader()
        writer.writerows(all_samples)

    with summary_csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=("test", "passed", "details"),
        )
        writer.writeheader()

        for result in results:
            details = {
                key: value
                for key, value in result.items()
                if key not in {"test", "passed"}
            }
            writer.writerow(
                {
                    "test": result["test"],
                    "passed": int(bool(result["passed"])),
                    "details": json.dumps(
                        details,
                        sort_keys=True,
                    ),
                }
            )

    overall_pass = all(
        bool(result["passed"])
        for result in results
    )

    summary = {
        "physics_dt": sim_dt,
        "ccd_enabled": True,
        "field_length": FIELD_HALF_LENGTH * 2.0,
        "field_width": FIELD_HALF_WIDTH * 2.0,
        "ball_radius": BALL_RADIUS,
        "overall_pass": overall_pass,
        "tests": results,
    }

    summary_path.write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    print()
    print("===== Soccer physics smoke results =====")

    for result in results:
        state = "PASS" if result["passed"] else "FAIL"
        details = {
            key: value
            for key, value in result.items()
            if key not in {"test", "passed"}
        }
        print(
            f"{state}: {result['test']} "
            f"{json.dumps(details, sort_keys=True)}"
        )

    print(f"SAMPLES={samples_path}")
    print(f"SUMMARY={summary_path}")
    print(f"SUMMARY_CSV={summary_csv_path}")

    if overall_pass:
        print("SOCCER_PHYSICS_SMOKE_PASS")
    else:
        print("SOCCER_PHYSICS_SMOKE_REVIEW_REQUIRED")
        raise SystemExit(2)


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
