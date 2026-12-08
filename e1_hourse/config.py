"""E1 Horse Flat policy interface from the 2026-12-08_16-22-03 training run."""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
POLICY_PATH = ROOT / "model/policy_4999.onnx"
URDF_PATH = ROOT / "robot/E1_horse24dof_0106/E1_24dof_0106.urdf"
SCENE_PATH = URDF_PATH.with_name("scene.xml")
BASE_BODY = "base"
FREE_JOINT = "floating_base_joint"
BASE_HEIGHT = 0.722

LEG_ORDER = ("FR", "FL", "RR", "RL")
LEG_JOINTS = ("thigh", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
JOINT_NAMES = tuple(
    f"{leg}_{joint}_joint" for leg in LEG_ORDER for joint in LEG_JOINTS
) + (
    "Front_roll_joint",
    "After_roll_joint",
)
FOOT_NAMES = tuple(f"{leg}_ankle_roll_link" for leg in LEG_ORDER)
ACTION_SIZE = len(JOINT_NAMES)
OBSERVATION_SIZE = 9 + 3 * ACTION_SIZE

SIM_DT = 0.005
DECIMATION = 4
SUBSTEPS = 2
PHYSICS_DT = SIM_DT / SUBSTEPS
POLICY_DT = SIM_DT * DECIMATION
STEPS_PER_ACTION = DECIMATION * SUBSTEPS

RIGHT_STANCE = (-0.275, -0.20, 0.0, 0.55, -0.275, 0.20)
LEFT_STANCE = (-0.275, 0.20, 0.0, 0.55, -0.275, -0.20)
DEFAULT_Q = np.array((RIGHT_STANCE + LEFT_STANCE) * 2 + (0.0, 0.0))
ACTION_SCALE = np.array((0.22, 0.10, 0.10, 0.22, 0.22, 0.10) * 4 + (0.08, 0.08))
KP = np.array((125.0, 95.0, 55.0, 145.0, 85.0, 48.0) * 4 + (85.0, 85.0))
KD = np.array((6.0, 4.75, 3.0, 6.5, 4.0, 2.5) * 4 + (4.75, 4.75))
EFFORT_LIMIT = np.array((60.0, 36.0, 36.0, 36.0, 36.0, 14.0) * 4 + (14.0, 14.0))

OBSERVATION_CLIP = 100.0
POSITION_TARGET_CLIP = 100.0
COMMAND_LIMIT = np.array((1.0, 1.0, 1.0))  # vx, vy (m/s), yaw rate (rad/s)
PLANAR_COMMAND_THRESHOLD = 0.2  # m/s, from UniformThresholdVelocityCommand
CONTACT_FRICTION = 0.55  # Midpoint of the training robot's randomized sliding friction.


def finite_vector(value, size: int, label: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (size,) or not np.all(np.isfinite(result)):
        raise ValueError(f"Expected {size} finite {label} values, got {result.shape}")
    return result


def velocity_command(value) -> np.ndarray:
    command = np.clip(finite_vector(value, 3, "command"), -COMMAND_LIMIT, COMMAND_LIMIT)
    if np.linalg.norm(command[:2]) <= PLANAR_COMMAND_THRESHOLD:
        command[:2] = 0.0
    return command


def gamepad_command(stick) -> np.ndarray:
    stick = np.clip(finite_vector(stick, 3, "gamepad axis"), -1.0, 1.0)
    return velocity_command(stick * COMMAND_LIMIT)


def build_observation(
    angular_velocity, gravity, command, q, dq, previous_action
) -> np.ndarray:
    q_rel = finite_vector(q, ACTION_SIZE, "joint position") - DEFAULT_Q
    values = (
        (finite_vector(angular_velocity, 3, "base angular velocity"), 0.25),
        (finite_vector(gravity, 3, "projected gravity"), 1.0),
        (finite_vector(command, 3, "command"), 1.0),
        (q_rel, 1.0),
        (finite_vector(dq, ACTION_SIZE, "joint velocity"), 0.05),
        (finite_vector(previous_action, ACTION_SIZE, "previous action"), 1.0),
    )
    terms = [
        np.clip(vector, -OBSERVATION_CLIP, OBSERVATION_CLIP) * scale
        for vector, scale in values
    ]
    return np.concatenate(terms).astype(np.float32)


def action_targets(action) -> np.ndarray:
    action = finite_vector(action, ACTION_SIZE, "policy action")
    return np.clip(
        DEFAULT_Q + ACTION_SCALE * action, -POSITION_TARGET_CLIP, POSITION_TARGET_CLIP
    )
