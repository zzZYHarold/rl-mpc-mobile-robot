# 移动机器人避障：采样 MPC 与强化学习

[English](README.en.md) · [快速开始](#快速开始) · [实验数据](https://github.com/zzZYHarold/rl-mpc-mobile-robot/releases/tag/results-v1.0.0)

**当 MPC 已经生成了一批可行轨迹，机器人该选哪一条？** 低速机器人靠近障碍物时，眼前几步既可以向前沿障碍绕行，也可以减速等待。采样模型预测控制（MPC）能预测这些动作的运动后果。我们研究的是，近端策略优化（PPO）能否从同一批合法候选中学会选择有利于到达目标的轨迹。

## 一次候选选择如何发生

<a href="docs/figures/selector-zh.svg"><picture>
  <source media="(max-width: 600px)" srcset="docs/figures/selector-zh-mobile.svg">
  <img src="docs/figures/selector-zh.png" alt="MPC 生成并筛查 256 条候选；PPO 选择合法索引，执行端复核首步命令，仿真回执进入下一步。下部展开 Actor 和 Critic。">
</picture></a>

**预测。** 每个 0.1 秒的仿真控制步，MPC 使用机器人状态、目标、障碍物几何和地图边界推演 256 条速度序列。每条轨迹压缩为 16 个特征，其中包括首步线速度与角速度、预测终点、朝目标推进的距离和最小净空。读者可以在源码里看到完整特征表和可行性掩码的生成过程。[候选生成与特征](rl_mpc/controllers/candidate_selector.py)

**选择。** 策略的上下文包含 36 维状态观测、2 维已执行命令和 1 维剩余时间。Actor 用同一个编码器处理每条候选，结合上下文打分，屏蔽非法项后取最高分或按概率采样。调换候选顺序，对应分数也随之调换。Critic 将合法候选的编码取均值，与上下文一起估计状态价值。它的输出用于学习。[掩码 Actor–Critic](rl_mpc/controllers/candidate_policy.py)

**执行。** 选择器返回当前批次中的索引。执行端核对批次编号与掩码，复核所选序列的第一步速度。若所有候选都失效，索引 256 成为唯一合法动作，请求停车。仿真返回新状态和实际施加的命令，回执通过检查后再推进控制步。[控制循环](rl_mpc/autonomy/selector_session.py) · [仿真环境](rl_mpc/envs/ppo_selector_env.py)

| 控制方式 | 高层输出 | 谁决定速度 |
| --- | --- | --- |
| [纯采样 MPC](rl_mpc/controllers/mpc_controller.py) | 按代价选出一段速度序列 | MPC 执行首步并重新规划；快速示例采用此方式。 |
| [PPO 局部航点 → MPC](rl_mpc/envs/rl_mpc_env.py) | 机器人坐标系中的航点，每五个控制步更新 | MPC 在这五步内逐步求解速度。 |
| [PPO 候选选择器](rl_mpc/controllers/candidate_selector.py) | 当前 MPC 批次中的合法索引 | 所选序列提供首步速度，执行端进行最终复核。 |

## 两个实验回答了什么

![上图显示三个训练种子的控制修正量均下降；下图显示轮换起点后 argmax 到达数上升、概率采样到达数下降。](docs/figures/results-zh.png)

**动作级融合能否减少 MPC 对策略的修正？** Phase 7C 研究的是较早的接口：策略提出物理参考速度，MPC 对它进行修正。在无附加扰动的 MuJoCo 差速仿真中，每个配置、每个训练种子评估相同的 50 张随机与 50 张困难未见地图。基线与目标配置按种子 51、52、53 等权汇总，成功率均为 **85.33%**。三个种子的修正量中位数均下降。先在各自种子内计算相对降幅，再取平均，得到 **42.60%**。[逐种子数据 `phase7c_clean.csv`](https://github.com/zzZYHarold/rl-mpc-mobile-robot/releases/tag/results-v1.0.0)

**让选择器轮换训练起点，有助于到达目标吗？** 在同一空场的三个训练起点上，用种子 25–27 比较原采样方式与轮换方式，评估窗口为 300 步。始终选最高分动作时，到达数从 **2/9 升至 6/9**；按策略概率采样时，从 **23/27 降至 18/27**。轮换起点改善了这组起点上的确定性决策，但采样结果变差，尚无据此推广到未见障碍地图的证据。[到达计数 `selector_300.csv`](https://github.com/zzZYHarold/rl-mpc-mobile-robot/releases/tag/results-v1.0.0)

### 硬件与离线计时

现场观察到低速响应和停车。控制更新出现间断，实车连续闭环避障与到点仍待验证。C0 补丁只经过离线验证。同一输入在两种环境各重放 20 次，首次调用与后续 19 次中位数在 WSL 为 **43.227 / 41.459 ms**，在 ROS 虚拟机为 **91.453 / 64.633 ms**。ROS 虚拟机的首次调用超过了 80 ms 预算。[逐次耗时 `c0_timing.csv`](https://github.com/zzZYHarold/rl-mpc-mobile-robot/releases/tag/results-v1.0.0)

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

## 使用这份仓库

- **运行仿真。** 上面的种子 7 轨迹展示纯 MPC 的一次导航。更多入口和控制器回归命令见[脚本导航](scripts/README.md)。
- **复算与重绘。** 从仓库根目录执行下列命令，校验并解压 [results v1](https://github.com/zzZYHarold/rl-mpc-mobile-robot/releases/tag/results-v1.0.0)。三张 CSV 支持文中统计量的复算。重演逐地图 MuJoCo 实验还需原始实验输入。
- **阅读选择器。** 从 [Gym 环境](rl_mpc/envs/ppo_selector_env.py)的一次 step 跟进[控制循环](rl_mpc/autonomy/selector_session.py)，对照[策略网络](rl_mpc/controllers/candidate_policy.py)与[接口配置](configs/ppo_selector_contract.json)。

```bash
curl -fLO https://github.com/zzZYHarold/rl-mpc-mobile-robot/releases/download/results-v1.0.0/rl-mpc-results-redacted-v1.zip
echo '0faad338b289a4afd1a3bab4cbded3d2da8803725adb63c2198e66ce31c66c39  rl-mpc-results-redacted-v1.zip' | sha256sum -c -
python3 -m zipfile -e rl-mpc-results-redacted-v1.zip results-v1
python3 results-v1/verify.py
python scripts/plot_results.py results-v1 --output results/comparisons.png
```

绘图命令默认生成英文标签。中文图可加 `--language zh`，需要支持中文的字体，可用 `--font` 指定字体文件。

代码采用 [MIT](LICENSE)，自有图表和结果数据采用 [CC BY 4.0](LICENSES/CC-BY-4.0.txt)。[许可与署名](LICENSING.md)
