<div align="center">

# RL + Sampling MPC for Mobile Robot Obstacle Avoidance

**Simulation code, diagnostic studies, and reproducible research results combining Proximal Policy Optimization (PPO) with Sampling MPC**

<p align="center"><a href="LICENSE"><img src="https://img.shields.io/badge/Code-MIT-1B365D.svg" alt="Code License: MIT" /></a> <a href="LICENSES/CC-BY-4.0.txt"><img src="https://img.shields.io/badge/Data%20%26%20Figures-CC%20BY%204.0-0F766E.svg" alt="Data & Figures: CC BY 4.0" /></a> <a href="requirements-demo.txt"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg" alt="Python 3.10+" /></a> <a href="https://github.com/zzZYHarold/rl-mpc-mobile-robot/releases/tag/results-v1.0.0"><img src="https://img.shields.io/badge/Results-v1.0.0-C2410C.svg" alt="Release v1.0.0" /></a></p>

[中文](README.md) · [Architecture](#system-architecture) · [Results](#experimental-results--diagnostics) · [Hardware Demo](#real-robot-demo--hardware-boundaries) · [Quick Start](#quick-start) · [Release Data](https://github.com/zzZYHarold/rl-mpc-mobile-robot/releases/tag/results-v1.0.0)

</div>

---

## Highlights & Paradigm Evolution

In cluttered, low-speed navigation, end-to-end reinforcement learning frequently stalls without explicit physical constraints, while pure sampling MPC depends heavily on finite horizons and hand-tuned costs. We investigate a decoupled hierarchical design—**MPC generates and screens feasible trajectories, PPO selects among legal candidates, and a hard safety gate validates execution**—alongside multi-generation simulation benchmarks, selector diagnostics, and low-speed hardware link verification.

| Phase 7C Benchmark | Correction Penalty λ* | Step 41/42 Handoff | ROS VM Offline Solve |
| :---: | :---: | :---: | :---: |
| **2,000 Episodes · 0 Collisions** | **−42.60% Median Correction** | **6 / 6 Arrivals (0 Gate Overrides)** | **64.6 ms Median (< 80 ms)** |

| Paradigm | Role Division | Key Findings & Bottlenecks | Entry Point |
| :--- | :--- | :--- | :--- |
| **Pure PPO** (RL-only) | Direct velocity output `(v, ω)` | Lacks explicit constraints; **3.33%** arrival across 100 unseen maps (96.7% timeout) | [`train_rl.py`](scripts/train_rl.py) |
| **Pure Sampling MPC** | Receding-horizon rollout & cost ranking | **88.00%** arrival (oracle geometry), 0 collisions; low-speed stalls reduced 66 → 0 | [`mpc_controller.py`](rl_mpc/controllers/mpc_controller.py) |
| **Action / Waypoint RL+MPC** | PPO proposes velocity or local waypoint; MPC tracks/corrects | **85.33%** arrival, 0 collisions; λ* cuts median correction by **42.60%** | [`rl_mpc_env.py`](rl_mpc/envs/rl_mpc_env.py) |
| **PPO Candidate Selector** *(main)* | MPC rolls out 256 feasible candidates; PPO selects masked index | Decouples safety screening from decision-making; falls back to stop index `256` | [`candidate_selector.py`](rl_mpc/controllers/candidate_selector.py) |

## System Architecture

<p align="center">
  <img src="docs/figures/selector-en.png" alt="MPC candidate generation and permutation-equivariant masked PPO candidate selection architecture" width="100%" />
</p>

<p align="center">
  <sub>Fig. 1. MPC candidate generation and permutation-equivariant masked PPO actor–critic architecture · <a href="docs/figures/selector-en.svg">Open vector diagram (SVG)</a></sub>
</p>

- **Candidate Generation & Feasibility Screening** ([`candidate_selector.py`](rl_mpc/controllers/candidate_selector.py)): Every `0.1 s` control step, sampling MPC rolls out 256 velocity sequences, extracts 16 trajectory features per candidate, and builds a binary feasibility mask from obstacle geometry and map bounds.
- **Permutation-Equivariant Actor–Critic Selection** ([`candidate_policy.py`](rl_mpc/controllers/candidate_policy.py)): A shared candidate encoder scores all 256 rollouts equivariantly (reordering candidates reorders their scores identically), masking invalid actions before softmax selection. The critic mean-pools valid candidate embeddings to estimate state value and exposes a `sg[·]` gradient-detach diagnostic point.
- **Hard Safety Gate & Receipt Loop** ([`selector_session.py`](rl_mpc/autonomy/selector_session.py) · [`ppo_selector_env.py`](rl_mpc/envs/ppo_selector_env.py)): The executor verifies the batch ID and mask before extracting the first step `(v, ω)`. If all 256 rollouts are invalid, index `256` becomes the sole legal action and triggers a deterministic stop; the control clock advances only after receipt validation.

## Experimental Results & Diagnostics

### 1. Phase 7C Multi-Regime Benchmark (100 Unseen Maps)

<p align="center">
  <img src="docs/figures/fig-phase7c-en.png" alt="Phase 7C four-controller arrival rates across clean and mismatch regimes and per-seed lambda* correction reduction" width="100%" />
</p>

Across 100 unseen MuJoCo differential-drive maps (50 random + 50 hard; 2,000 episodes total), every evaluated controller records **0 collisions**. Learned policies are equal-weighted over independent training seeds, while Pure MPC\* uses simulation truth geometry as a reference. Adding the correction penalty λ* preserves **85.33%** clean arrival rate while lowering median PPO–MPC control correction in 3/3 seeds (51–53) by an equal-weight mean of **42.60%**.

### 2. PPO Candidate Selector Diagnostics

<p align="center">
  <img src="docs/figures/fig-selector-diag-en.png" alt="Shared value-gradient detach learning curve and Step 41/42 MPC-PPO handoff comparison" width="100%" />
</p>

On a controlled two-direction synthetic task, detaching critic gradients (`sg[·]`) from the shared candidate encoder crosses the 80% threshold earlier (608 vs 962 steps) but degrades late to **25.3%** (vs 84.5% baseline), showing that gradient detachment alone does not guarantee stability. In Step 41/42 closed-loop handoffs across six fixed obstacle-free starts, transferring off-heading PPO trajectories to MPC rescues all three prior failures (**6/6** arrivals, 0 hard-gate overrides over 2,193 steps), whereas transferring MPC to PPO remains at **3/6**—pinpointing off-heading recovery ranking as the core selector bottleneck.

### 3. Interleaved Start Sampling & C0 Offline Latency

<p align="center">
  <img src="docs/figures/fig-sampling-timing-en.png" alt="Three-start interleaved sampling comparison and C0 offline 20-call solve latency" width="100%" />
</p>

Interleaving the three empty-map training starts across seeds 25–27 (300-step window) improves deterministic `argmax` arrivals from **2/9 to 6/9**, but reduces stochastic policy sampling from **23/27 to 18/27** (below the 8/9 uniform baseline), so adoption is deferred. In offline C0 timing replays (20 identical calls per environment), WSL runs at 43.2 ms cold / **41.5 ms** median, while the ROS VM exceeds the 80 ms budget only on its first call (91.5 ms) and stays at **64.6 ms** median (max 73.7 ms < 80 ms) with 20/20 matching actions.

## Real-Robot Demo & Hardware Boundaries

<p align="center">
  <img src="docs/figures/real-robot-demo.gif" alt="SCOUT MINI with Livox Mid-360 controlled indoor low-speed obstacle avoidance demo" width="600" />
</p>

<p align="center">
  <sub>SCOUT MINI with Livox Mid-360 controlled indoor low-speed obstacle avoidance demo (4× muted preview of 43 s recording; audio and device metadata stripped)</sub>
</p>

| Verification Stage | Scope & Setup | Quantitative Metrics & Current Boundary |
| :--- | :--- | :--- |
| **Low-Speed MPC Repair** | 128 low-speed cases + 260 disturbed maps | Full-episode stalls **66 → 0**; zero-forward ratio **69.1% → 27.1%**; 260/260 arrived |
| **Livox Mid-360 Static Check** | Empty / Front / Left / Right scenes | After removing redundant 180° extrinsic flip: **100% / 91.9% / 88.4%** hit rates |
| **SCOUT MINI Control Link** | Dual-TCP isolation (`0.35 s` watchdog) | **30.09 s** zero-violation static check; low-speed CAN, watchdog & e-stop verified |
| **ROS VM Offline Timing** | 20 identical offline C0 calls | Subsequent 19 calls: **64.6 ms** median, **73.7 ms** max < 80 ms (cold start 91.5 ms) |

> **Scope note**: Each verification stage was evaluated independently and cannot be combined into an end-to-end hardware score. On-robot experiments cover low-speed link checks, e-stop behavior, and controlled indoor obstacle-avoidance demos; long-horizon autonomous closed-loop navigation on hardware remains unverified.

## Quick Start

Run a CPU-only 3-way obstacle-avoidance comparison (**Pure PPO vs. Pure Sampling MPC vs. PPO + Sampling MPC**) on Linux or WSL (Python 3.10+) with zero PyTorch installation required—lightweight NumPy actor weights (`models/ppo_rl_mpc_demo.npz` and `models/ppo_rl_only_demo.npz`, exported from trained checkpoints) are bundled directly in the repository:

```bash
git clone https://github.com/zzZYHarold/rl-mpc-mobile-robot.git
cd rl-mpc-mobile-robot
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-demo.txt
python scripts/run_demo.py --compare-all --world hard --seed 21
```

Reference output, saving the side-by-side trajectory triptych to `results/demo_compare_hard.png`:

```text
rl_only world=hard seed=21 success=False collision=False steps=350 path=14.682m clr=0.060m
mpc     world=hard seed=21 success=False collision=False steps=350 path=2.925m clr=0.245m
rl_mpc  world=hard seed=21 success=True  collision=False steps=187 path=8.781m clr=0.171m
```

<p align="center">
  <img src="docs/figures/demo-compare-hard-seed21.png" alt="Three-controller trajectory comparison on hard world seed 21: Pure PPO, Pure Sampling MPC, and PPO + Sampling MPC" width="100%" />
</p>

<p align="center">
  <sub>Single-map illustration on <code>hard</code> (seed 21): Pure PPO overshoots and times out, Pure Sampling MPC stalls in a local obstacle pocket, while PPO + Sampling MPC routes cleanly through the lower corridor in 187 steps with zero collisions (see Phase 7C above for aggregate 100-map statistics).</sub>
</p>

### Tests & One-Command Figure Replot

```bash
# 1. Run controller and environment unit tests
python -m unittest discover -s tests

# 2. Regenerate all bilingual result figures from docs/data/
python scripts/plot_results.py --language both
```

To independently verify the immutable [`results-v1.0.0`](https://github.com/zzZYHarold/rl-mpc-mobile-robot/releases/tag/results-v1.0.0) release archive:

```bash
curl -fLO https://github.com/zzZYHarold/rl-mpc-mobile-robot/releases/download/results-v1.0.0/rl-mpc-results-redacted-v1.zip
echo '0faad338b289a4afd1a3bab4cbded3d2da8803725adb63c2198e66ce31c66c39  rl-mpc-results-redacted-v1.zip' | sha256sum -c -
python3 -m zipfile -e rl-mpc-results-redacted-v1.zip results-v1
python3 results-v1/verify.py
```

See [`scripts/README.md`](scripts/README.md) for optional PPO training dependencies (`requirements.txt`) and additional simulation scripts.

## Limitations & Licensing

- **Perception boundary**: Pure MPC reference runs and candidate-selector simulations use known static obstacle geometry rather than raw LiDAR-only perception.
- **Generalization & hardware boundary**: Interleaved start training improved deterministic `argmax` at the cost of stochastic sampling on three empty-map starts, and generalization to unseen obstacle maps—as well as autonomous long-horizon hardware navigation—remains open.
- **Archive boundary**: This public repository provides core simulation code, de-identified CSV summaries in [`docs/data/`](docs/data/), and plotting scripts; full raw training logs, checkpoints, and per-map replays remain in private team archives.

Code is licensed under the [MIT License](LICENSE). Project-owned figures, demo media, and result datasets are licensed under [CC BY 4.0](LICENSES/CC-BY-4.0.txt). See [`LICENSING.md`](LICENSING.md) for attribution details.
