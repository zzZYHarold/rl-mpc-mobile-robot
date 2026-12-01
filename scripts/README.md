# 运行入口 · Running the software

Run these commands from the repository root. 从仓库根目录运行。

| 任务 / Task | 命令 / Command |
| :--- | :--- |
| 单次轨迹演示 / Generate a trajectory | `python scripts/run_demo.py --controller mpc --world simple --seed 7` |
| 控制器与环境测试 / Controller and environment tests | `python -m unittest discover -s tests` |
| 一键重绘全部中英结果图 / Replot bilingual result figures | `python scripts/plot_results.py --language both` |
| 仅绘制英文结果图 / Replot English figures only | `python scripts/plot_results.py --language en --output-dir results/figures` |
| 安装可选 PPO 依赖 / Install optional PPO dependencies | `python -m pip install -r requirements.txt` |
| 查看 PPO 训练参数 / Inspect training options | `python scripts/train_rl.py --help` |

[train_rl.py](train_rl.py) supports direct control and RL+MPC simulation training. Use `--mode rl_mpc --policy-action-parameterization local_waypoint` for the waypoint interface. 训练脚本支持直接控制和与 MPC 配合的策略。上述两个参数选择局部航点接口。

The candidate selector has a separate [Gymnasium environment](../rl_mpc/envs/ppo_selector_env.py) and [masked actor–critic](../rl_mpc/controllers/candidate_policy.py). The action mask covers 256 trajectory candidates and a stop action. 选择器使用独立的仿真环境与带动作掩码的策略。
