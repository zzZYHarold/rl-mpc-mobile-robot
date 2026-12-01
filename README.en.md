# Mobile robot obstacle avoidance with sampling MPC and reinforcement learning

[中文](README.md) · [Quick start](#quick-start) · [Experiment data](https://github.com/zzZYHarold/rl-mpc-mobile-robot/releases/tag/results-v1.0.0)

**Once MPC has generated feasible trajectories, which one should the robot follow?** A slow-moving robot approaching an obstacle can make progress along its edge or slow down and wait. Sampling model predictive control (MPC) predicts the consequences of those velocity commands. We studied whether a policy trained with proximal policy optimization (PPO) could choose goal-reaching trajectories from the same set of legal candidates.

## One candidate-selection decision

<picture><source media="(max-width: 600px)" srcset="docs/figures/selector-en-mobile.svg"><img src="docs/figures/selector-en.png" alt="MPC generates and screens 256 trajectories. PPO selects a legal index, the executor checks its first command and the simulated plant returns feedback. The lower panel expands the actor and critic."></picture>

[Open the vector diagram](docs/figures/selector-en.svg)

**Predict.** Every 0.1 s of simulated time, MPC rolls out 256 velocity sequences using the robot state, goal, obstacle geometry and map bounds. It summarizes each trajectory with 16 features, including the first linear and angular velocities, predicted endpoint, progress toward the goal and minimum clearance. The candidate generator defines these features and constructs the feasibility mask. [Candidate generator and feature definitions](rl_mpc/controllers/candidate_selector.py)

**Select.** The policy context combines a 36-dimensional state observation, the two components of the applied command and one time-remaining value. The actor applies the same encoder to every candidate, scores each one in context and masks invalid scores before sampling or taking the argmax. Reordering candidates reorders their scores. The critic combines the mean of the legal candidate embeddings with the context to estimate state value for learning. [Masked actor–critic](rl_mpc/controllers/candidate_policy.py)

**Execute.** The selector returns an index into the current batch. The executor checks the batch ID and action mask, then gates the first command of the selected sequence. If all candidates are invalid, index 256 is the only legal action and requests a stop. The simulator returns its new state and applied command. The control clock advances after the receipt is validated. [Control loop](rl_mpc/autonomy/selector_session.py) · [Simulation environment](rl_mpc/envs/ppo_selector_env.py)

| Controller | High-level output | Source of the velocity command |
| --- | --- | --- |
| [Sampling MPC](rl_mpc/controllers/mpc_controller.py) | A velocity sequence selected by cost | MPC applies the first command and replans. The quick start runs this baseline. |
| [PPO waypoint guidance → MPC](rl_mpc/envs/rl_mpc_env.py) | A robot-frame waypoint, updated every five control steps | MPC computes a velocity at each of those steps. |
| [PPO candidate selector](rl_mpc/controllers/candidate_selector.py) | A legal index in the current MPC batch | The selected sequence supplies the first command for the final execution check. |

## What the experiments show

![All three seeds show smaller median corrections. Interleaving the training starts increased argmax arrivals and reduced arrivals under probability sampling.](docs/figures/results-en.png)

**Can an action-level policy reduce how much MPC corrects it?** Phase 7C evaluated an earlier interface in which the policy proposed a physical velocity reference for MPC to correct. Under clean MuJoCo differential-drive dynamics, each configuration and training seed used the same 50 random and 50 hard unseen maps. With equal weight for seeds 51, 52 and 53, the baseline and target configurations both reached **85.33% success**. Median correction fell in all three seeds. Computing the relative reduction within each seed and then averaging gives **42.60%**. [Per-seed data in `phase7c_clean.csv`](https://github.com/zzZYHarold/rl-mpc-mobile-robot/releases/tag/results-v1.0.0)

**Does interleaving training starts help the selector reach the goal?** We compared the original sampling scheme with interleaved starts across seeds 25–27, using three training starts in one obstacle-free scene and a 300-step evaluation window. Under argmax evaluation, interleaving the starts increased arrivals from **2/9 to 6/9**. Under probability sampling, arrivals fell from **23/27 to 18/27**. The improvement was specific to deterministic decisions on these starts. Generalization to unseen obstacle maps remains open. [Arrival counts in `selector_300.csv`](https://github.com/zzZYHarold/rl-mpc-mobile-robot/releases/tag/results-v1.0.0)

### Hardware observations and offline timing

Field observations established low-speed response and stopping. Interruptions between control updates left continuous closed-loop avoidance and goal arrival unverified on the robot. The C0 patch was tested offline. Each environment replayed the same input 20 times. The first call and the median of the next 19 took **43.227 / 41.459 ms** on WSL and **91.453 / 64.633 ms** on the ROS virtual machine. The first VM call exceeded the 80 ms budget. [Individual calls in `c0_timing.csv`](https://github.com/zzZYHarold/rl-mpc-mobile-robot/releases/tag/results-v1.0.0)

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

## Using this repository

- **Run a simulation.** The seed-7 trajectory above illustrates one pure MPC run. The [script guide](scripts/README.md) lists simulator entry points and controller tests.
- **Recalculate and replot.** From the repository root, verify and extract the [results v1 release](https://github.com/zzZYHarold/rl-mpc-mobile-robot/releases/tag/results-v1.0.0) with the commands below. The three CSVs reproduce the reported statistics. Per-map MuJoCo replay requires additional experiment inputs.
- **Read the selector.** Follow one step from the [Gym environment](rl_mpc/envs/ppo_selector_env.py) into the [control loop](rl_mpc/autonomy/selector_session.py), with the [policy network](rl_mpc/controllers/candidate_policy.py) and [interface configuration](configs/ppo_selector_contract.json) alongside.

```bash
curl -fLO https://github.com/zzZYHarold/rl-mpc-mobile-robot/releases/download/results-v1.0.0/rl-mpc-results-redacted-v1.zip
echo '0faad338b289a4afd1a3bab4cbded3d2da8803725adb63c2198e66ce31c66c39  rl-mpc-results-redacted-v1.zip' | sha256sum -c -
python3 -m zipfile -e rl-mpc-results-redacted-v1.zip results-v1
python3 results-v1/verify.py
python scripts/plot_results.py results-v1 --output results/comparisons.png
```

The plot defaults to English. To render Chinese labels, add `--language zh` and install a CJK font or pass its path with `--font`.

Code is licensed under [MIT](LICENSE). Project-owned figures and result data use [CC BY 4.0](LICENSES/CC-BY-4.0.txt). [Licensing and attribution](LICENSING.md)
