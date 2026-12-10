"""Run the E1 Quadruped Flat policy directly from its MuJoCo XML."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from enum import Enum
import math
from pathlib import Path
import sys
import time

import mujoco
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from e1_hourse import config
from e1_wheel.gamepad import Gamepad, GamepadDisconnected, monitor


class ControlState(Enum):
    IDLE = "IDLE"
    GO_TO_DEFAULT = "GO_TO_DEFAULT"
    STANDBY = "STANDBY"
    INFERENCE = "INFERENCE"
    DAMPING = "DAMPING"
    EXIT = "EXIT"


class OnnxPolicy:
    def __init__(self, path: Path):
        import onnxruntime as ort

        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Policy does not exist: {path}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        try:
            self.session = ort.InferenceSession(
                str(path), sess_options=options, providers=["CPUExecutionProvider"]
            )
        except Exception as error:
            raise RuntimeError(
                f"Could not load {path}. Keep its .onnx.data beside it.\n{error}"
            ) from error
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("Expected one policy input and one output")
        self.input, self.output = inputs[0], outputs[0]
        for tensor, width in (
            (self.input, config.OBSERVATION_SIZE),
            (self.output, config.ACTION_SIZE),
        ):
            if (
                tensor.type != "tensor(float)"
                or len(tensor.shape) != 2
                or tensor.shape[1] != width
            ):
                raise ValueError(
                    f"Expected a float32 policy tensor with width {width}, got {tensor.name}: {tensor.shape}"
                )
            if isinstance(tensor.shape[0], int) and tensor.shape[0] != 1:
                raise ValueError(
                    f"Expected batch size 1, got {tensor.name}: {tensor.shape}"
                )
        standing = np.zeros(config.OBSERVATION_SIZE, dtype=np.float32)
        standing[5] = -1.0
        self(standing)
        print(
            f"[POLICY] {path} | {config.OBSERVATION_SIZE} observations -> {config.ACTION_SIZE} actions (CPU)"
        )

    def __call__(self, observation: np.ndarray) -> np.ndarray:
        (action,) = self.session.run(
            [self.output.name], {self.input.name: observation[None, :]}
        )
        if action.shape != (1, config.ACTION_SIZE):
            raise ValueError(f"Unexpected action shape: {action.shape}")
        return config.finite_vector(action[0], config.ACTION_SIZE, "policy action")


class QuadrupedSimulation:
    def __init__(self, args: argparse.Namespace, policy: OnnxPolicy | None):
        self.args, self.policy = args, policy
        self.model = mujoco.MjModel.from_xml_path(str(args.model))
        self.model.opt.timestep = config.PHYSICS_DT
        self.model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        self.base_id = self.model.body(config.BASE_BODY).id
        self.floor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        if self.floor_id < 0:
            raise ValueError(
                "The MuJoCo XML needs a floor geom named 'floor' for sim2sim"
            )
        self.foot_ids = np.array(
            [self.model.body(name).id for name in config.FOOT_NAMES]
        )
        root = self.model.joint(config.FREE_JOINT).id
        self.joint_ids = np.array(
            [self.model.joint(name).id for name in config.JOINT_NAMES]
        )
        self.q_indices = self.model.jnt_qposadr[self.joint_ids]
        self.dq_indices = self.model.jnt_dofadr[self.joint_ids]
        self.validate_model(root)
        self.servo_ids = self.configure_position_servos()
        self.data = mujoco.MjData(self.model)
        self.command = np.zeros(3)
        self.previous_action = np.zeros(config.ACTION_SIZE)
        self.records = []
        self.policy_steps = 0
        self.min_height = config.BASE_HEIGHT
        self.reset()
        print(
            f"[MUJOCO] {mujoco.__version__} | {1 / config.PHYSICS_DT:g} Hz physics, {1 / config.POLICY_DT:g} Hz policy"
        )

    def validate_model(self, root: int):
        model = self.model
        if (model.nq, model.nv, model.nu) != (
            7 + config.ACTION_SIZE,
            6 + config.ACTION_SIZE,
            config.ACTION_SIZE,
        ):
            raise ValueError(
                f"Expected one free base and {config.ACTION_SIZE} actuated joints"
            )
        if (
            model.jnt_type[root] != mujoco.mjtJoint.mjJNT_FREE
            or model.jnt_qposadr[root] != 0
            or model.jnt_bodyid[root] != self.base_id
        ):
            raise ValueError(
                f"Expected {config.FREE_JOINT} as the first joint on {config.BASE_BODY}"
            )
        if not np.all(model.jnt_type[self.joint_ids] == mujoco.mjtJoint.mjJNT_HINGE):
            raise ValueError("Quadruped policy joints must all be hinges")

    def configure_position_servos(self) -> np.ndarray:
        model = self.model
        joint_motors = model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT
        actuator_ids = []
        for name, joint_id in zip(config.JOINT_NAMES, self.joint_ids):
            matches = np.flatnonzero(
                joint_motors & (model.actuator_trnid[:, 0] == joint_id)
            )
            if len(matches) != 1:
                raise ValueError(f"Expected exactly one joint actuator for {name}")
            actuator_ids.append(matches[0])
        ids = np.array(actuator_ids)
        if (
            not np.all(model.actuator_dyntype[ids] == mujoco.mjtDyn.mjDYN_NONE)
            or not np.all(model.actuator_gaintype[ids] == mujoco.mjtGain.mjGAIN_FIXED)
            or not np.all(model.actuator_biastype[ids] == mujoco.mjtBias.mjBIAS_NONE)
            or not np.allclose(model.actuator_gear[ids], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        ):
            raise ValueError(
                "Expected direct-drive <motor> actuators with gear=1 in the XML"
            )
        effort_range = np.column_stack((-config.EFFORT_LIMIT, config.EFFORT_LIMIT))
        if not np.all(model.actuator_ctrllimited[ids]) or not np.allclose(
            model.actuator_ctrlrange[ids], effort_range
        ):
            raise ValueError(
                "XML motor ctrlrange values must match the training effort limits"
            )

        # Convert the loaded torque motors to position targets in memory. The old
        # control bounds are torque limits, so apply them to actuator force.
        model.actuator_biastype[ids] = mujoco.mjtBias.mjBIAS_AFFINE
        model.actuator_biasprm[ids, 0] = 0.0
        model.actuator_ctrllimited[ids] = False
        model.actuator_forcelimited[ids] = True
        model.actuator_forcerange[ids] = effort_range
        return ids

    def set_servos(self, damping: bool = False):
        kp = 0.0 if damping else config.KP
        self.model.actuator_gainprm[self.servo_ids, 0] = kp
        self.model.actuator_biasprm[self.servo_ids, 1] = -kp
        self.model.actuator_biasprm[self.servo_ids, 2] = -config.KD

    def reset(self):
        # Preserve the simulation timestamp so a recorded run remains continuous after Back.
        elapsed = self.data.time
        mujoco.mj_resetData(self.model, self.data)
        self.data.time = elapsed
        self.data.qpos[:7] = (0.0, 0.0, config.BASE_HEIGHT, 1.0, 0.0, 0.0, 0.0)
        self.data.qpos[self.q_indices] = config.DEFAULT_Q
        self.data.ctrl[self.servo_ids] = config.DEFAULT_Q
        self.set_servos()
        self.command.fill(0.0)
        self.previous_action.fill(0.0)
        mujoco.mj_forward(self.model, self.data)
        self.change_state(ControlState.IDLE)

    def change_state(self, state: ControlState):
        self.state = state
        print(f"[STATE] {state.value}", flush=True)

    def enter_damping(self):
        self.set_servos(damping=True)
        self.data.ctrl[self.servo_ids] = 0.0
        self.command.fill(0.0)
        self.previous_action.fill(0.0)
        self.change_state(ControlState.DAMPING)

    def base_velocity(self) -> np.ndarray:
        velocity = np.empty(6)
        # XBODY expresses the twist in the base link frame, as in the training observations.
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_XBODY, self.base_id, velocity, 1
        )
        return velocity

    def observation(self) -> np.ndarray:
        gravity = -self.data.xmat[self.base_id].reshape(3, 3)[2]
        return config.build_observation(
            self.base_velocity()[:3],
            gravity,
            self.command,
            self.data.qpos[self.q_indices],
            self.data.qvel[self.dq_indices],
            self.previous_action,
        )

    def foot_contacts(self) -> np.ndarray:
        touching = set()
        for contact in self.data.contact:
            if contact.efc_address < 0:
                continue
            if contact.geom1 == self.floor_id:
                touching.add(self.model.geom_bodyid[contact.geom2])
            elif contact.geom2 == self.floor_id:
                touching.add(self.model.geom_bodyid[contact.geom1])
        return np.array([body in touching for body in self.foot_ids])

    def tick(self, command: np.ndarray, events: set[str]):
        if self.state is ControlState.INFERENCE:
            self.command[:] = command
        if "exit" in events:
            self.enter_damping()
            self.change_state(ControlState.EXIT)
            return
        if "reset" in events:
            self.reset()
            return
        if "damp" in events:
            self.enter_damping()
        elif "stand" in events:
            self.interpolation_start = self.data.qpos[self.q_indices].copy()
            self.interpolation_time = 0.0
            self.command.fill(0.0)
            self.previous_action.fill(0.0)
            self.set_servos()
            self.change_state(ControlState.GO_TO_DEFAULT)
        elif "start" in events:
            if self.state is ControlState.STANDBY and self.policy is not None:
                self.command.fill(0.0)
                self.previous_action.fill(0.0)
                self.change_state(ControlState.INFERENCE)
            else:
                print(
                    "[GAMEPAD] Press X and wait for STANDBY before starting inference"
                )

        if self.state is ControlState.IDLE:
            return
        if self.state is ControlState.GO_TO_DEFAULT:
            self.interpolation_time += config.POLICY_DT
            fraction = min(self.interpolation_time / self.args.init_duration, 1.0)
            blend = 0.5 * (1.0 - math.cos(math.pi * fraction))
            self.data.ctrl[self.servo_ids] = self.interpolation_start + blend * (
                config.DEFAULT_Q - self.interpolation_start
            )
            if fraction == 1.0:
                self.change_state(ControlState.STANDBY)
        elif self.state is ControlState.STANDBY:
            self.data.ctrl[self.servo_ids] = config.DEFAULT_Q
        elif self.state is ControlState.INFERENCE:
            observation = self.observation()
            action = self.policy(observation)
            self.data.ctrl[self.servo_ids] = config.action_targets(action)
            self.previous_action[:] = action
            self.policy_steps += 1

        mujoco.mj_step(self.model, self.data, nstep=config.STEPS_PER_ACTION)
        mujoco.mj_forward(self.model, self.data)
        for warning in (
            mujoco.mjtWarning.mjWARN_BADQPOS,
            mujoco.mjtWarning.mjWARN_BADQVEL,
            mujoco.mjtWarning.mjWARN_BADQACC,
        ):
            if self.data.warning[warning].number:
                raise RuntimeError(f"MuJoCo reported unstable dynamics: {warning.name}")
        if not np.all(np.isfinite(self.data.qpos)) or not np.all(
            np.isfinite(self.data.qvel)
        ):
            raise RuntimeError("Non-finite MuJoCo state")
        self.min_height = min(self.min_height, float(self.data.qpos[2]))
        if self.args.record and self.state is ControlState.INFERENCE:
            velocity = self.base_velocity()
            self.records.append(
                dict(
                    time=self.data.time,
                    observations=observation,
                    actions=action,
                    command=self.command.copy(),
                    base_pose=self.data.qpos[:7].copy(),
                    base_linear_velocity=velocity[3:],
                    base_angular_velocity=velocity[:3],
                    joint_position=self.data.qpos[self.q_indices],
                    joint_velocity=self.data.qvel[self.dq_indices],
                    joint_target=self.data.ctrl[self.servo_ids],
                    actuator_effort=self.data.actuator_force[self.servo_ids],
                    foot_contact=self.foot_contacts(),
                )
            )

    def save_recording(self):
        if not self.args.record:
            return
        if not self.records:
            print("[RECORD] No policy steps to save")
            return
        columns = {
            key: np.stack([row[key] for row in self.records]) for key in self.records[0]
        }
        path = self.args.record
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as stream:
            np.savez_compressed(
                stream,
                **columns,
                joint_names=config.JOINT_NAMES,
                foot_names=config.FOOT_NAMES,
            )
        print(f"[RECORD] {path} ({len(self.records)} policy steps)")

    def run(self, gamepad: Gamepad | None):
        viewer_context = nullcontext(None)
        if not self.args.headless:
            from mujoco import viewer as mj_viewer

            viewer_context = mj_viewer.launch_passive(self.model, self.data)
        prescribed = (
            config.velocity_command(self.args.command)
            if self.args.command is not None
            else np.zeros(3)
        )
        last_log = -math.inf
        try:
            with viewer_context as viewer:
                if viewer is not None:
                    viewer.cam.distance = 2.7
                    viewer.cam.elevation = -20
                    viewer.cam.azimuth = 135
                while self.state is not ControlState.EXIT:
                    if viewer is not None and not viewer.is_running():
                        break
                    if (
                        self.args.duration
                        and self.data.time >= self.args.duration - 1e-9
                    ):
                        break
                    started = time.perf_counter()
                    with viewer.lock() if viewer is not None else nullcontext():
                        try:
                            if gamepad is not None:
                                stick, events = gamepad.read()
                                command = config.gamepad_command(stick)
                            else:
                                command = prescribed
                                events = set()
                                if self.state is ControlState.IDLE:
                                    events = {"stand"}
                                elif (
                                    self.state is ControlState.STANDBY
                                    and self.policy is not None
                                ):
                                    events = {"start"}
                        except GamepadDisconnected:
                            self.tick(np.zeros(3), {"exit"})
                            raise
                        self.tick(command, events)
                        if self.args.gamepad_debug and (
                            events or started - last_log >= 0.2
                        ):
                            last_log = started
                            velocity = self.base_velocity()
                            print(
                                f"[CONTROL] {self.state.value} cmd={np.round(self.command, 3)} "
                                f"actual={np.round(velocity[[3, 4, 2]], 3)}",
                                flush=True,
                            )
                        if viewer is not None:
                            viewer.cam.lookat[:] = self.data.xpos[self.base_id]
                    if viewer is not None:
                        viewer.sync()
                    if gamepad is not None or viewer is not None:
                        time.sleep(
                            max(0.0, config.POLICY_DT - (time.perf_counter() - started))
                        )
        finally:
            self.set_servos(damping=True)
            self.data.ctrl[self.servo_ids] = 0.0
            self.save_recording()
        velocity = self.base_velocity()
        print(
            f"[RESULT] state={self.state.value} time={self.data.time:.2f}s policy_steps={self.policy_steps} "
            f"base_xyz={np.round(self.data.qpos[:3], 3)} min_height={self.min_height:.3f}m "
            f"actual_vx_vy_wz={np.round(velocity[[3, 4, 2]], 3)} feet={self.foot_contacts().astype(int)}"
        )
        return 0


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=config.POLICY_PATH)
    parser.add_argument(
        "--model",
        type=Path,
        default=config.MODEL_PATH,
        help="Path to the Quadruped MJCF scene",
    )
    parser.add_argument(
        "--headless", action="store_true", help="Run without opening a viewer"
    )
    parser.add_argument("--gamepad-index", type=int, default=0)
    parser.add_argument(
        "--gamepad-debug",
        action="store_true",
        help="Print commands and actual base velocity",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Simulated seconds; 0 means unlimited in gamepad mode",
    )
    parser.add_argument(
        "--init-duration",
        type=float,
        default=2.0,
        help="Time to interpolate to the stand pose",
    )
    parser.add_argument(
        "--record",
        type=Path,
        help="Save policy observations, actions and diagnostics to an NPZ",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--test-gamepad", action="store_true", help="Monitor gamepad axes and buttons"
    )
    mode.add_argument(
        "--validate-policy-only",
        action="store_true",
        help="Load and check the ONNX policy",
    )
    mode.add_argument(
        "--command",
        nargs=3,
        type=float,
        metavar=("VX", "VY", "WZ"),
        help="Run a fixed command without a gamepad",
    )
    mode.add_argument(
        "--pd-only",
        action="store_true",
        help="Check the default stance without policy inference or a gamepad",
    )
    args = parser.parse_args(argv)
    if args.gamepad_index < 0:
        parser.error("--gamepad-index must be non-negative")
    if not math.isfinite(args.init_duration) or args.init_duration <= 0.0:
        parser.error("--init-duration must be finite and positive")
    if not math.isfinite(args.duration) or args.duration < 0.0:
        parser.error("--duration must be finite and non-negative")
    if args.command is not None and not all(map(math.isfinite, args.command)):
        parser.error("--command requires three finite values")
    if args.command is not None or args.pd_only:
        args.duration = args.duration or (args.init_duration + 5.0)
        if args.duration <= args.init_duration:
            parser.error("--duration must exceed --init-duration for scripted runs")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        if args.test_gamepad:
            with Gamepad(args.gamepad_index) as gamepad:
                monitor(gamepad, args.duration)
            return 0
        policy = None if args.pd_only else OnnxPolicy(args.policy)
        if args.validate_policy_only:
            return 0
        if args.command is not None or args.pd_only:
            return QuadrupedSimulation(args, policy).run(None)
        with Gamepad(args.gamepad_index) as gamepad:
            return QuadrupedSimulation(args, policy).run(gamepad)
    except KeyboardInterrupt:
        return 130
    except (RuntimeError, ValueError, OSError) as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
