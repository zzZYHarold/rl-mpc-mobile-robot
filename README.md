<div align="center">

# RL + Sampling MPC 移动机器人智能避障与自适应控制

**融合强化学习（PPO）与采样式模型预测控制（Sampling MPC）的仿真代码、诊断分析与可复算研究结果**

<p align="center"><a href="LICENSE"><img src="https://img.shields.io/badge/Code-MIT-1B365D.svg" alt="Code License: MIT" /></a> <a href="LICENSES/CC-BY-4.0.txt"><img src="https://img.shields.io/badge/Data%20%26%20Figures-CC%20BY%204.0-0F766E.svg" alt="Data & Figures: CC BY 4.0" /></a> <a href="requirements-demo.txt"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg" alt="Python 3.10+" /></a> <a href="https://github.com/zzZYHarold/rl-mpc-mobile-robot/releases/tag/results-v1.0.0"><img src="https://img.shields.io/badge/Results-v1.0.0-C2410C.svg" alt="Release v1.0.0" /></a></p>

[English](README.en.md) · [系统架构](#系统架构) · [实验结果](#实验结果与诊断) · [实车演示](#实车演示与硬件边界) · [快速开始](#快速开始) · [复现数据](https://github.com/zzZYHarold/rl-mpc-mobile-robot/releases/tag/results-v1.0.0)

</div>

---

## 核心成果与范式演进

在密集障碍与受限低速场景下，纯强化学习容易因缺少显式约束而超时停滞，纯 MPC 则受限于有限时域与人工代价。本项目围绕 **“MPC 生成并筛查可行轨迹 → PPO 在合法候选空间内择优 → 硬安全门控最终执行”** 的分层解耦思路，系统完成了多代控制接口的仿真对照、选择器机理诊断与实车低速链路验证。

| Phase 7C 百图基准 | 修正惩罚 λ* 收益 | 第 41/42 步切换诊断 | ROS VM 离线求解 |
| :---: | :---: | :---: | :---: |
| **2,000 回合 · 0 碰撞** | **修正量中位 −42.60%** | **6 / 6 全到达（0 门改写）** | **中位 64.6 ms（< 80 ms）** |

| 控制范式 | 接口分工 | 主要发现与核心瓶颈 | 代码入口 |
| :--- | :--- | :--- | :--- |
| **纯 PPO**（RL-only） | 端到端输出速度 `(v, ω)` | 缺显式约束，百图到达率 **3.33%**（96.7% 超时） | [`train_rl.py`](scripts/train_rl.py) |
| **纯采样 MPC** | 滚动采样并按代价择优 | 仿真真值下达 **88.00%**、0 碰撞；低速停滞已从 66 降至 0 | [`mpc_controller.py`](rl_mpc/controllers/mpc_controller.py) |
| **动作 / 航点级 RL+MPC** | PPO 提议速度或局部航点，MPC 修正/跟踪 | 百图达 **85.33%**、0 碰撞；λ* 使修正量降 **42.60%** | [`rl_mpc_env.py`](rl_mpc/envs/rl_mpc_env.py) |
| **PPO 候选选择器**（主架构） | MPC 生成 256 合法候选，PPO 掩码选索引 | 安全筛查与策略解耦，全不可行时进入 `256` 号停车分支 | [`candidate_selector.py`](rl_mpc/controllers/candidate_selector.py) |

## 系统架构

<p align="center">
  <img src="docs/figures/selector-zh.png" alt="MPC 候选生成与置换等变 PPO 候选选择系统架构图" width="100%" />
</p>

<p align="center">
  <sub>图 1　MPC 候选生成与置换等变可掩码 PPO 候选选择系统架构 · <a href="docs/figures/selector-zh.svg">查看矢量原图 (SVG)</a></sub>
</p>

- **候选生成与可行性筛查**（[`candidate_selector.py`](rl_mpc/controllers/candidate_selector.py)）：每 `0.1 s` 控制步由采样 MPC 推演 256 条速度序列，提取 16 维轨迹特征并基于障碍几何与地图边界生成可行性掩码。
- **置换等变 Actor–Critic 择优**（[`candidate_policy.py`](rl_mpc/controllers/candidate_policy.py)）：共享候选编码器对 256 条候选等变打分（候选重排不改变对应得分），合法掩码屏蔽非法动作；Critic 对合法候选编码均值池化估计状态价值，并支持 `sg[·]` 梯度阻断诊断。
- **硬安全门控与回执闭环**（[`selector_session.py`](rl_mpc/autonomy/selector_session.py) · [`ppo_selector_env.py`](rl_mpc/envs/ppo_selector_env.py)）：执行端核对批次编号与掩码后提取所选序列的首步 `(v, ω)`；当全部候选均不可行时，索引 `256` 成为唯一合法动作触发系统停车，经回执校验后推进下一控制步。

## 实验结果与诊断

### 1. Phase 7C 百图多工况基准

<p align="center">
  <img src="docs/figures/fig-phase7c-zh.png" alt="Phase 7C 四控制器百图多工况到达率对比与 lambda* 修正量降幅" width="100%" />
</p>

在 100 张全新未见地图（50 随机 + 50 困难，MuJoCo 差速仿真，合计 2,000 回合）中，四类控制器均实现 **0 碰撞**；学习方法按独立训练种子等权汇总，纯 MPC\* 使用仿真真值几何作参考。引入修正惩罚 λ* 后，标准工况维持 **85.33%** 到达率，且 3/3 训练种子（51–53）的 PPO–MPC 控制修正量中位数全部下降，等权相对降幅 **42.60%**。

### 2. PPO 候选选择器机理诊断

<p align="center">
  <img src="docs/figures/fig-selector-diag-zh.png" alt="共享价值梯度阻断学习曲线与第 41/42 步切换对照" width="100%" />
</p>

在固定左右方向合成任务上，对 Critic 侧共享候选编码施加 `sg[·]` 梯度阻断虽更早突破 80% 达标线（608 vs 962 步），但末两轮退化至 **25.3%**（无熵基线 84.5%），说明单纯阻断共享价值梯度并非稳定修复。在 6 组固定空场起点的第 41/42 步切换对照中，将已偏航轨迹交给 MPC 接管可救回全部 3 条原失败回合（**6/6** 到达，2,193 步安全门改写为 0），而由 MPC 起步交回 PPO 仍停留在 **3/6**，将瓶颈精确收束至偏航状态下的纠偏候选排序。

### 3. 三起点轮换采样与 C0 离线实时性

<p align="center">
  <img src="docs/figures/fig-sampling-timing-zh.png" alt="三起点轮换采样到达对比与 C0 离线 20 次求解耗时折线图" width="100%" />
</p>

在同一空场的三个训练起点上（种子 25–27，300 步评估窗口），轮换起点采样将确定性 `argmax` 到达数从 **2/9 提升至 6/9**，但按策略概率采样从 **23/27 降至 18/27**（低于共享均匀基线 8/9），因此暂缓采用。在 C0 补丁的 20 次同包离线重放计时中，WSL 本机冷启动 / 后续中位耗时为 **43.2 / 41.5 ms**；ROS 虚拟机仅首次冷启动（91.5 ms）超出 80 ms 实时预算，后续 19 次中位 **64.6 ms**（最大 73.7 ms < 80 ms），且 20 次动作输出完全一致。

## 实车演示与硬件边界

<p align="center">
  <img src="docs/figures/real-robot-demo.gif" alt="SCOUT MINI 搭载 Livox Mid-360 室内受控低速绕障演示" width="600" />
</p>

<p align="center">
  <sub>SCOUT MINI 搭载 Livox Mid-360 室内受控低速绕障演示（4× 加速静音预览，原始时长 43 s，已清除音轨与设备元数据）</sub>
</p>

| 验证阶段 | 试验范围与条件 | 核心定量指标与当前边界 |
| :--- | :--- | :--- |
| **低速 MPC 修复** | 128 低速条件 + 260 扰动用例 | 整段停滞 **66 → 0**；零前进比 **69.1% → 27.1%**；260 扰动全到达 |
| **Livox Mid-360 静态验证** | 空 / 前 / 左 / 右四场景 | 修正外参多余 180° 翻转后，三向障碍命中率 **100% / 91.9% / 88.4%** |
| **SCOUT MINI 控制链路** | 双 TCP 通道隔离（`0.35 s` watchdog） | 静态无运动 **30.09 s** 零越界；低速走通 CAN、看门狗与急停闭环 |
| **ROS VM 离线求解计时** | 20 次同包 C0 离线重放 | 后续 19 次中位 **64.6 ms**、最大 **73.7 ms < 80 ms**（冷启动 91.5 ms） |

> **边界说明**：以上各阶段均独立评测，不混拼跨阶段成功率；实车当前仅完成低速链路、急停与室内受控绕障演示，长程自主避障与到点闭环仍待独立验证。

## 快速开始

在 Linux / WSL 的 Python 3.10+ 环境下，无需安装 PyTorch（仓内附轻量化 NumPy 导出的已训练 PPO 权重 `models/ppo_rl_mpc_demo.npz` 与 `models/ppo_rl_only_demo.npz`），纯 CPU 即可一键运行困难障碍地图上的 **纯 PPO / 纯采样 MPC / PPO + 采样 MPC** 三控制器对比：

```bash
git clone https://github.com/zzZYHarold/rl-mpc-mobile-robot.git
cd rl-mpc-mobile-robot
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-demo.txt
python scripts/run_demo.py --compare-all --world hard --seed 21
```

参考输出，三联轨迹对比图保存至 `results/demo_compare_hard.png`：

```text
rl_only world=hard seed=21 success=False collision=False steps=350 path=14.682m clr=0.060m
mpc     world=hard seed=21 success=False collision=False steps=350 path=2.925m clr=0.245m
rl_mpc  world=hard seed=21 success=True  collision=False steps=187 path=8.781m clr=0.171m
```

<p align="center">
  <img src="docs/figures/demo-compare-hard-seed21.png" alt="困难地图 hard (seed 21) 上纯 PPO、纯采样 MPC 与 PPO + 采样 MPC 的三联轨迹对比" width="100%" />
</p>

<p align="center">
  <sub>困难场景 <code>hard</code>（seed 21）单图对比示例：纯 PPO 偏离目标超时，纯采样 MPC 陷入局部障碍兜超时，PPO + Sampling MPC 从下方通道绕行并在 187 步零碰撞到达（全量百图统计见上方 Phase 7C 基准）。</sub>
</p>

### 单元测试与一键复算重绘

```bash
# 1. 运行控制器与环境单元测试
python -m unittest discover -s tests

# 2. 基于仓内脱敏汇总表 docs/data/ 一键重绘全部中英结果图
python scripts/plot_results.py --language both
```

如需独立校验公开 Release [`results-v1.0.0`](https://github.com/zzZYHarold/rl-mpc-mobile-robot/releases/tag/results-v1.0.0) 的原始脱敏包：

```bash
curl -fLO https://github.com/zzZYHarold/rl-mpc-mobile-robot/releases/download/results-v1.0.0/rl-mpc-results-redacted-v1.zip
echo '0faad338b289a4afd1a3bab4cbded3d2da8803725adb63c2198e66ce31c66c39  rl-mpc-results-redacted-v1.zip' | sha256sum -c -
python3 -m zipfile -e rl-mpc-results-redacted-v1.zip results-v1
python3 results-v1/verify.py
```

可选 PPO 训练依赖与更多运行入口见 [`scripts/README.md`](scripts/README.md)。

## 局限性与许可

- **感知假设边界**：纯 MPC 基准与候选选择器仿真当前使用已知静态障碍几何，不直接等同于纯 LiDAR 感知下的性能表现。
- **泛化与硬件边界**：选择器在空场三起点轮换中呈现出确定性提升与概率采样下降的分歧，尚未推广验证至未见障碍地图；实车自主长程导航尚未验证。
- **归档范围**：公开仓内提供全部核心仿真源码、[`docs/data/`](docs/data/) 脱敏汇总表与可重绘脚本；完整逐地图原始日志与训练权重保留在团队私有归档中。

代码采用 [MIT License](LICENSE)，项目自有图表、演示动图与结果数据采用 [CC BY 4.0](LICENSES/CC-BY-4.0.txt)，署名方式见 [`LICENSING.md`](LICENSING.md)。
