# E1 Quadruped MuJoCo sim2sim

默认策略是 `e1_quadruped_flat/2026-12-09_10-16-20` 导出的 `model/flat/policy_9999.onnx`。ONNX 和外部权重须成对存放，文件名沿用导出名。策略在 CPU 上运行，输入为 87 维观测，输出 26 维动作。MuJoCo 以 400 Hz 推进，策略以 50 Hz 推理。

脚本直接加载 `robot/e1_quadruped/mjcf/E1_Quadruped.xml`。XML 自带地面和 26 个 `gear=1` 的 `<motor>`。脚本在内存中把这些电机配置成位置伺服，将原力矩范围用作输出上限，并应用训练的 `Kp` 和 `Kd`。默认基座高度、关节顺序和动作缩放从 `config.py` 读取。

## 手柄操作

在仓库根目录执行，使用 Wheel 已有的 `e1_deploy` 环境。

```bash
source e1_deploy/bin/activate
python e1_hourse/scripts/sim2sim.py --validate-policy-only
python e1_hourse/scripts/sim2sim.py --test-gamepad
python e1_hourse/scripts/sim2sim.py
```

| 手柄输入 | 操作 |
| --- | --- |
| X | 以当前位置为起点插值到默认站姿，然后进入 `STANDBY` |
| A | 在 `STANDBY` 启动策略 |
| Y | 进入阻尼，关节 `Kp=0`，保留 `Kd` |
| Back | 重置姿态并回到 `IDLE` |
| B | 退出 |
| 左摇杆 | 前后和横移速度 |
| 右摇杆左右 | 偏航角速度 |

手柄输入直接使用 `e1_wheel/gamepad.py`。摇杆松开时，速度指令归零，策略仍在运行。速度每轴的满量程由 `config.py` 的 `COMMAND_LIMIT` 控制。训练中的平移速度阈值为 `0.2 m/s`，低于或等于此值的平移指令归零。右摇杆直接给偏航角速度，训练时该输入由航向误差生成。

## 无手柄验证

```bash
python e1_hourse/scripts/sim2sim.py --headless --pd-only --duration 5
python e1_hourse/scripts/sim2sim.py --headless --command 0 0 0 --duration 9
python e1_hourse/scripts/sim2sim.py --headless --command 0.4 0 0 --duration 9 --record /tmp/e1_quadruped_forward.npz
```

`--duration` 包含站姿插值时间。`--record` 每次推理保存策略观测、原始动作、实际机身速度、关节目标、执行器力矩和四足的地面接触。关节和足端顺序保存在 `joint_names` 和 `foot_names` 中。`--gamepad-debug` 可在运行中打印速度指令和实际速度。

改场景时可以直接编辑 XML，或者用 `--model` 指定另一份 Quadruped MJCF。脚本按名称 `floor` 统计四足接触，平地场景应保留这个几何体和它的碰撞配置。可用 `--policy` 指定同一输入输出约定的其他 Quadruped ONNX。切换到不同训练配置的 checkpoint 时，应核对关节顺序、动作缩放、观测缩放和速度范围。
