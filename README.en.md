# Reinforcement learning and MPC for mobile robot obstacle avoidance

[中文](README.md) · [Simulation and control code](rl_mpc/) · [Results and data](https://github.com/zzZYHarold/rl-mpc-mobile-robot/releases/tag/results-v1.0.0)

How should a mobile robot turn LiDAR readings, a goal and its state into linear and angular velocity commands? This project explored different roles for PPO policies alongside sampling-based model predictive control (MPC). The research has concluded. This repository contains a 2D simulator, a reproducible trajectory plot and selected de-identified measurements from three experiments.

## Three controller architectures

| Architecture | Decision at each step |
| --- | --- |
| [Sampling MPC](rl_mpc/controllers/mpc_controller.py) | Rolls out candidate velocity sequences, scores goal distance, obstacles and control effort, then executes the first command and replans. |
| [PPO waypoint guidance → MPC](rl_mpc/envs/rl_mpc_env.py) | The policy proposes a waypoint in the robot frame. It is held for five control steps while MPC computes velocity commands each step. |
| [PPO candidate selector](rl_mpc/controllers/candidate_policy.py) | MPC generates 256 candidates. The policy selects an index under a legal-action mask. A dedicated stop action handles the all-invalid case. |

## Results

| Experiment and conditions | Observation |
| --- | --- |
| Phase 7C · clean MuJoCo differential-drive simulation | Each configuration and training seed was evaluated on 50 random and 50 hard unseen maps. Weighted equally across training seeds 51, 52 and 53, both historical physical-velocity-reference RL+MPC configurations achieved **85.33% success**. The target configuration reduced median control correction by **42.60%**, averaging the relative reductions computed per seed. |
| PPO selector · three training starts in one obstacle-free scene | Across training seeds 25–27 with a 300-step evaluation window, interleaving the training starts increased argmax arrivals from **2/9 to 6/9**. Arrivals under probability sampling fell from **23/27 to 18/27**. |

**Hardware status.** Field observations covered low-speed response and stopping. Interruptions between control updates left closed-loop avoidance and goal arrival unverified. The C0 patch was tested offline. Each environment replayed one input 20 times. The first call and the median of the next 19 took 43.227 and 41.459 ms on WSL, and 91.453 and 64.633 ms on the ROS virtual machine.

## Quick start

Run the CPU-only sampling MPC example on Linux or WSL with Python 3.10.

```bash
git clone https://github.com/zzZYHarold/rl-mpc-mobile-robot.git
cd rl-mpc-mobile-robot
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-demo.txt
python scripts/run_demo.py --controller mpc --world simple --seed 7
```

The reference run prints the following line and writes `results/demo_mpc.png`. Path length and minimum clearance are in metres.

```text
controller=mpc world=simple seed=7 success=True collision=False timeout=False path_length=8.756 steps=155 min_clearance=0.200
```

![Sampling MPC reaches the goal around obstacles in the simple world with seed 7](docs/figures/mpc-simple-seed7.png)

## Recalculate results and explore the code

The [results Release](https://github.com/zzZYHarold/rl-mpc-mobile-robot/releases/tag/results-v1.0.0) contains three CSVs with per-seed metrics, arrival counts and individual call timings. Its `verify.py` uses the Python standard library. The download command works anonymously once the repository is public.

```bash
curl -fLO https://github.com/zzZYHarold/rl-mpc-mobile-robot/releases/download/results-v1.0.0/rl-mpc-results-redacted-v1.zip
echo '0faad338b289a4afd1a3bab4cbded3d2da8803725adb63c2198e66ce31c66c39  rl-mpc-results-redacted-v1.zip' | sha256sum -c -
python3 -m zipfile -e rl-mpc-results-redacted-v1.zip results-v1
python3 results-v1/verify.py
```

The tables reproduce the statistics above. Per-map MuJoCo replay and trained policies require additional experiment inputs. The 2D quick start illustrates a single MPC navigation run.

- The [script guide](scripts/README.md) covers the simulation, PPO interfaces and controller tests.
- The [configurations](configs/) define simulator and controller parameters, training defaults and selector actions.
- Project-owned software uses [MIT](LICENSE). Project-owned reports, figures and result data use [CC BY 4.0](LICENSES/CC-BY-4.0.txt). See [licensing and attribution](LICENSING.md) for the script included in the data package.
