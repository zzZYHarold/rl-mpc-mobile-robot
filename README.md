# 强化学习与模型预测控制的移动机器人避障

[English](README.en.md) · [仿真与控制代码](rl_mpc/) · [结果与数据](https://github.com/zzZYHarold/rl-mpc-mobile-robot/releases/tag/results-v1.0.0)

移动机器人根据激光雷达、目标位置和自身状态选择线速度与角速度。本项目研究 PPO 策略在导航中承担不同任务时，与采样模型预测控制（MPC）如何配合。研究已结项。本仓提供二维仿真代码、可重复生成的轨迹图，以及三项实验的脱敏数据摘录。

## 三种控制架构

| 架构 | 每步决策 |
| --- | --- |
| [采样 MPC](rl_mpc/controllers/mpc_controller.py) | 对候选速度序列预测轨迹，综合目标距离、障碍物和控制代价，执行所选序列的第一步后重新规划。 |
| [PPO 局部航点 → MPC](rl_mpc/envs/rl_mpc_env.py) | 策略给出机器人坐标系中的局部航点。高层航点保持五个控制步，底层 MPC 逐步计算速度。 |
| [PPO 候选选择器](rl_mpc/controllers/candidate_policy.py) | MPC 产生 256 个候选，策略在合法动作掩码内选择索引。所有候选都失效时使用专用停车动作。 |

## 实验结果

| 实验与范围 | 观察 |
| --- | --- |
| Phase 7C · clean MuJoCo 差速仿真 | 每个配置、每个训练种子在 50 张随机和 50 张困难未见地图上评估。对种子 51、52、53 等权汇总，两组历史物理速度参考 RL+MPC 配置的成功率均为 **85.33%**。逐种子计算控制修正量中位数的相对降幅后取平均，目标配置较基线降低 **42.60%**。 |
| PPO 选择器 · 同一空场的三个训练起点 | 在训练种子 25–27、300 步评估窗口内，改为轮换训练起点后，argmax 到达数从 **2/9 升到 6/9**，按策略概率采样的到达数从 **23/27 降到 18/27**。两种决策方式的变化方向不同。 |

**硬件进度。** 现场观察到低速响应和停车，控制更新间断，实车闭环避障与到点仍待验证。C0 补丁只经过离线验证。同一输入在两种环境各重放 20 次，WSL 首次及后续 19 次中位数为 43.227、41.459 ms，ROS 虚拟机为 91.453、64.633 ms。

## 快速开始

在 Linux 或 WSL 的 Python 3.10 环境运行纯 MPC 仿真。示例使用 CPU。

```bash
git clone https://github.com/zzZYHarold/rl-mpc-mobile-robot.git
cd rl-mpc-mobile-robot
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-demo.txt
python scripts/run_demo.py --controller mpc --world simple --seed 7
```

参考输出如下。路径长和最小间隙的单位均为米。脚本将轨迹保存到 `results/demo_mpc.png`。

```text
controller=mpc world=simple seed=7 success=True collision=False timeout=False path_length=8.756 steps=155 min_clearance=0.200
```

![种子 7 的纯 MPC 在简单场景内绕过障碍并到达目标](docs/figures/mpc-simple-seed7.png)

## 复算结果与代码导航

从[结果 Release](https://github.com/zzZYHarold/rl-mpc-mobile-robot/releases/tag/results-v1.0.0) 下载 ZIP。包内三张 CSV 分别提供逐训练种子指标、到达计数和逐次调用耗时。解压后的 `verify.py` 仅依赖 Python 标准库。以下命令用于仓库公开后的匿名下载。

```bash
curl -fLO https://github.com/zzZYHarold/rl-mpc-mobile-robot/releases/download/results-v1.0.0/rl-mpc-results-redacted-v1.zip
echo '0faad338b289a4afd1a3bab4cbded3d2da8803725adb63c2198e66ce31c66c39  rl-mpc-results-redacted-v1.zip' | sha256sum -c -
python3 -m zipfile -e rl-mpc-results-redacted-v1.zip results-v1
python3 results-v1/verify.py
```

这些表足以复算上面列出的统计量。逐地图 MuJoCo 重演及训练权重另需原实验输入。二维快速示例展示单次 MPC 导航。

- [脚本导航](scripts/README.md)列出仿真、PPO 接口和控制器测试的运行方式。
- [配置](configs/)保存地图与控制参数、PPO 训练默认值和选择器动作约定。
- 自有代码采用 [MIT](LICENSE)，自有报告、图表和结果数据采用 [CC BY 4.0](LICENSES/CC-BY-4.0.txt)。署名和数据包内脚本的许可见[许可说明](LICENSING.md)。
