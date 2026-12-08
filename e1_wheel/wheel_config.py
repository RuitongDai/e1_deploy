"""Deployment contract from RobotLab-Isaac-Velocity-Flat-E1-Wheel-v0.

Source: robot_lab/logs/rsl_rl/e1_wheel_flat/2026-11-17_13-44-56/params/env.yaml.
Observation clipping precedes scaling; action clipping follows scale + offset.
"""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
POLICY_PATH = ROOT / "model_isaac/rough/policy_19999.onnx"
URDF_PATH = ROOT / "robot/E1_DOG_v2/E1_DOG_wheel_no_head.urdf"
SCENE_PATH = ROOT / "robot/E1_DOG_v2/scene.xml"

LEG_ORDER = ("FR", "FL", "RR", "RL")
LEG_JOINT_NAMES = tuple(
    f"{leg}_{joint}_joint"
    for leg in LEG_ORDER
    for joint in ("thigh", "hip_roll", "hip_yaw", "calf")
)
WHEEL_JOINT_NAMES = tuple(f"{leg}_wheel_joint" for leg in LEG_ORDER)
JOINT_NAMES = LEG_JOINT_NAMES + WHEEL_JOINT_NAMES
OBSERVATION_SIZE = 69
ACTION_SIZE = 20

SIM_DT = 0.005
DECIMATION = 4
SUBSTEPS = 2
PHYSICS_DT = SIM_DT / SUBSTEPS
POLICY_DT = SIM_DT * DECIMATION
BASE_HEIGHT = 0.46
DEFAULT_Q = np.array([0.5, 0.0, 0.0, -1.0] * 4 + [0.0] * 4, dtype=np.float64)
ACTION_SCALE = np.array([0.25, 0.125, 0.125, 0.25] * 4 + [5.0] * 4)
KP = np.array([
    [60.0, 50.0, 30.0, 60.0],  # 前右腿 FR
    [60.0, 50.0, 30.0, 60.0],  # 前左腿 FL
    [60.0, 50.0, 30.0, 60.0],  # 后右腿 RR
    [60.0, 50.0, 30.0, 60.0],  # 后左腿 RL
    [0.0, 0.0, 0.0, 0.0],  # 四个轮子
]).reshape(-1)

KD = np.array([
    [3.0, 2.5, 1.5, 3.0],  # 前右腿 FR
    [3.0, 2.5, 1.5, 3.0],  # 前左腿 FL
    [3.0, 2.5, 1.5, 3.0],  # 后右腿 RR
    [3.0, 2.5, 1.5, 3.0],  # 后左腿 RL
    [0.5, 0.5, 0.5, 0.5],  # 四个轮子
]).reshape(-1)
EFFORT_LIMIT = np.array([60.0, 36.0, 15.0, 60.0] * 4 + [60.0] * 4)
# Nominal URDF speed limits; policy target clipping is configured separately.
VELOCITY_LIMIT = np.array([13.09, 13.61, 15.71, 13.09] * 4 + [13.09] * 4)
LEG_POSITION_TARGET_LIMIT = 100.0  # rad, applied after action scaling and offset
WHEEL_VELOCITY_TARGET_LIMIT = 100.0  # rad/s, applied after action scaling
# Full-stick velocity commands [vx (m/s), vy (m/s), wz (rad/s)] for sim and hardware.
COMMAND_LIMIT = np.array([1.0, 1.0, 1.0])
COMMAND_RATE_LIMIT_ENABLED = False
# Per-second command changes for vx, vy (m/s²) and wz (rad/s²).
COMMAND_ACCEL_LIMIT = np.array([1.0,0.5, 1.5])
COMMAND_DECEL_LIMIT = np.array([2.0, 2.0, 2.0])


def limit_command_rate(current: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Limit command changes per axis, stopping at zero before reversing."""
    if not COMMAND_RATE_LIMIT_ENABLED:
        return target

    next_target = np.where(current * target < 0.0, 0.0, target)
    speeding_up = np.abs(next_target) > np.abs(current)
    rate_limit = np.where(speeding_up, COMMAND_ACCEL_LIMIT, COMMAND_DECEL_LIMIT)
    max_step = rate_limit * POLICY_DT
    return current + np.clip(next_target - current, -max_step, max_step)


def finite_vector(value, size: int, label: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (size,) or not np.all(np.isfinite(result)):
        raise ValueError(
            f"Invalid {label}: expected {size} finite values, got {result.shape}"
        )
    return result


def gamepad_command(stick) -> np.ndarray:
    """Map normalized joystick axes to the shared velocity command range."""
    limits = finite_vector(COMMAND_LIMIT, 3, "command limits")
    if np.any(limits < 0.0):
        raise ValueError("Command limits must be non-negative")
    return np.clip(finite_vector(stick, 3, "gamepad input"), -1.0, 1.0) * limits


def build_observation(
    angular_velocity, gravity, command, q, dq, previous_action
) -> np.ndarray:
    """[ang_vel(3), gravity(3), command(3), q_rel(20), dq(20), action(20)]."""
    angular_velocity = finite_vector(angular_velocity, 3, "body angular velocity")
    gravity = finite_vector(gravity, 3, "projected gravity")
    command = finite_vector(command, 3, "command")
    q = finite_vector(q, ACTION_SIZE, "joint positions")
    dq = finite_vector(dq, ACTION_SIZE, "joint velocities")
    previous_action = finite_vector(previous_action, ACTION_SIZE, "previous raw action")
    relative_q = q - DEFAULT_Q
    relative_q[16:] = (
        0.0  # Keep all four dimensions, but remove unbounded wheel angles.
    )
    terms = (
        np.clip(angular_velocity, -100.0, 100.0) * 0.25,
        np.clip(gravity, -100.0, 100.0),
        np.clip(command, -100.0, 100.0),
        np.clip(relative_q, -100.0, 100.0),
        np.clip(dq, -100.0, 100.0) * 0.05,
        np.clip(previous_action, -100.0, 100.0),
    )
    return np.concatenate(terms).astype(np.float32)


def action_targets(action) -> np.ndarray:
    """Scale and clip 16 position targets (rad) and 4 velocity targets (rad/s)."""
    action = finite_vector(action, ACTION_SIZE, "policy action")
    offset = np.concatenate((DEFAULT_Q[:16], np.zeros(4)))
    targets = action * ACTION_SCALE + offset
    targets[:16] = np.clip(targets[:16], -LEG_POSITION_TARGET_LIMIT, LEG_POSITION_TARGET_LIMIT)
    targets[16:] = np.clip(targets[16:], -WHEEL_VELOCITY_TARGET_LIMIT, WHEEL_VELOCITY_TARGET_LIMIT)
    return targets
