# MultiLayerBitFlipNet: Weightless, Gradient-Free Active Question Routing for Symbolic Robotic Manipulation

A 3-layer, gradient-free, pure-binary neural routing architecture initialized to **all zeros** that learns robotic manipulation policies online from binary (`Yes`/`No`) symbolic oracle replies—without offline training datasets, floating-point weights, or backpropagation.

Instead of regressing continuous motor torques, **MultiLayerBitFlipNet** acts as an **Active Question Router** sitting above deterministic Operational Space Control (`OSC_POSITION`) and a zero-weight dual-camera HSV perception pipeline (`LazyVisionHub`). By predicting the single question most likely to return `Yes` at each control step, it invokes camera channels strictly on demand, distills human-auditable `AND / OR / EXCEPT` Boolean logic into packed 64-bit integer masks, and exports the converged policy to a **320-byte** binary checkpoint (`.bfn`) capable of frozen zero-shot transfer across distinct 7-DoF manipulators.

---

## Key Results (MuJoCo / Robosuite)

* **Zero Floating-Point Weights & Zero Gradients:** Learns online from an all-zero initial state inside a 2²⁵ = 33,554,432-state noisy input space (9 task flags + 16 random per-step distractor bits), eliminating **100% (`0 / 640`)** of distractor literals.
* **11× Compute Speedup & 95.2% Vision Reduction when compared with pure computation** Across 320 benchmark episodes on **Franka Panda** and **KUKA IIWA** under clean (`0.00`) and harsh flickering (`0.45`, $\pm 45\%$ brightness + Gaussian noise) lighting:
  * **1.00 query/step** (`79.5%` fewer oracle queries than tree baselines)
  * **15.5 camera frames/episode** (`95.2%` fewer camera decodes than eager polling; `91.1%` fewer than a stateless lazy tree)
  * **16.97 ms/episode** total robot compute (`10.99×` faster than `EagerTree`, `5.24×` faster than `LazyTree`, down to `23.0 µs/step` at full CPU turbo clock)
* **320-Byte Zero-Shot Cross-Robot Transfer:** A single 320-byte `.bfn` model trained solely on Franka Panda runs in strictly frozen inference mode (`update()` disabled) on both **Panda** and **KUKA IIWA** with **40/40 (100%)** task completion and **99.55%** first-try routing accuracy.

---

## Repository Structure

```text
robot_theory/
├── brain/
│   ├── __init__.py
│   ├── oracle_tree.py          # 9-question binary Yes (1) / No (0) symbolic task oracle
│   ├── bitflip_selector.py     # Phase 1 flat 128-row bit-flip lookup table baseline
│   └── bitflip_network.py      # 3-layer packed 64-bit MultiLayerBitFlipNet + .bfn/.json I/O
├── perception/
│   ├── __init__.py
│   ├── color_tracker.py        # Dual-camera HSV tracker with max-area static box lock
│   └── lazy_vision.py          # On-demand cached LazyVisionHub + timing isolation
├── models/
│   ├── panda_noise00.bfn       # Converged 320-byte raw binary checkpoint (Panda)
│   └── panda_noise00.json      # Human-auditable hex masks + decoded Boolean logic rules
├── env_cube_in_box.py          # Custom MuJoCo/Robosuite Cube-to-Box + retractable barrier env
├── run_robosuite.py            # Phase 1–3: Physics-state barrier & distractor stress tests
├── run_robosuite_vision.py     # Phase A: Zero-cheat-sheet dual-camera closed-loop test
├── benchmark_query_cost.py     # Phase B: 4-way query-cost & latency benchmark + model export
└── deploy_model.py             # Frozen zero-shot & adaptive deployment loader (.bfn / .json)
```

---

## Installation (Linux / Python 3.12)

Robosuite v1.4+ bundles DeepMind's official `mujoco` Python wheels, so no system-wide MuJoCo compilation is required. Pinning **Python 3.12** via [`uv`](https://docs.astral.sh/uv/) is recommended:

```bash
git clone https://github.com/<your-username>/robot_theory.git
cd robot_theory

uv venv -p 3.12 .venv
source .venv/bin/activate

uv pip install robosuite numpy opencv-python
```

> **Headless / OpenGL Note:** All benchmark and deployment scripts run headless by default (`has_renderer=False`, `has_offscreen_renderer=True`) for clean CPU timing. If enabling `--render` throws a GLFW/GL context conflict on your GPU driver, prefix the command with `MUJOCO_GL=egl` or use `--cam` for the lightweight OpenCV camera HUD only.

---

## Step-by-Step Execution Guide

### 1. Train & Run the 4-Way Query-Cost Benchmark (Exports `.bfn` & `.json`)

Runs 20 matched-spawn episodes each across four architectures (`EagerTree`, `LazyTree`, `LazyTree+Mem`, and `BitFlipRouter`) with 16 random distractor bits ($2^{25}$ states) and exports the converged 320-byte binary checkpoint and auditable JSON rule file to `models/`:

```bash
# Clean lighting (0.00 brightness noise) on Franka Panda
python benchmark_query_cost.py Panda 0.0

# Harsh +/-45% brightness flicker + Gaussian sensor noise on KUKA IIWA
python benchmark_query_cost.py IIWA 0.45
```

Inspect the distilled human-readable logic rules saved in the JSON checkpoint:

```bash
cat models/panda_noise00.json
```

### 2. Frozen Zero-Shot Deployment & Cross-Robot Transfer

Load the `.bfn` model trained on **Panda** in strictly frozen inference mode (`update()` disabled) and deploy it onto **Panda** or **KUKA IIWA**:

```bash
# Zero-shot inference on Franka Panda
python deploy_model.py models/panda_noise00.bfn --robot Panda --episodes 10

# Zero-shot cross-robot transfer to KUKA IIWA under +/-45% brightness flicker. Use --cam to show the overhead and the gripper cam
python deploy_model.py models/panda_noise00.bfn --robot IIWA --episodes 10 --noise 0.45
```

#### Optional Visualization & Adaptation Flags (`deploy_model.py`)

* `--cam` — Opens a live side-by-side **Overhead | Wrist** OpenCV HUD (green border = decoded frame, dimmed = skipped by lazy perception).
* `--render` — Opens both the 3D MuJoCo arm viewer and the live dual-camera HUD.
* `--adapt` — Enables online bit-flip updates during deployment to adapt to a new robot morphology in 1 episode.

```bash
# Watch live lazy dual-camera perception during zero-shot IIWA transfer
python deploy_model.py models/panda_noise00.bfn --robot IIWA --noise 0.45 --cam
```

### 3. Closed-Loop Dual-Camera Vision Test (Phase A)

Runs standalone online bit-flip learning directly on overhead + eye-in-hand RGB pixels without simulator ground-truth coordinates:

```bash
python run_robosuite_vision.py Panda 0.0
python run_robosuite_vision.py IIWA 0.45
```

---

## Steady-State Benchmark Summary (Episodes 11–20, 4-Run Mean) (example)

| Mode | Task Success | Queries / Ep | Queries / Step | CamFrames / Ep | Vision (ms) | Brain (ms) | Total Compute (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **EagerTree** (full polling) | 40 / 40 | 811.9 | 5.03 | 322.8 | 183.42 | 3.04 | 186.46 |
| **LazyTree** (stateless lazy) | 40 / 40 | 820.4 | 5.05 | 174.6 | 81.99 | 6.99 | 88.98 |
| **LazyTree+Mem** (hand-coded) | 40 / 40 | 807.4 | 5.05 | 15.8 | 6.93 | 6.96 | 13.89 |
| **BitFlipRouter (64-Bit)** | **40 / 40** | **166.5** | **1.00** | **15.5** | **8.10** | **8.87** | **16.97** |

---

## Distilled Symbolic Policy Example (`models/panda_noise00.json`)

After 10 episodes of online interaction with zero gradients and 16 random distractor bits firing every step, `MultiLayerBitFlipNet` compresses the 33.55M-state space into 96 active bits (`0 / 160` noise bits remaining):

```text
SHOULD_MOVE_OVER_CUBE    <= (NOT over_cube AND NOT at_cube_z AND NOT is_grasped AND NOT cube_lifted AND NOT high_clearance AND NOT barrier_active AND NOT over_box AND NOT post_release)
SHOULD_LOWER_TO_CUBE     <= (over_cube AND NOT at_cube_z AND NOT is_grasped AND NOT cube_lifted AND NOT high_clearance AND NOT barrier_active AND NOT over_box AND NOT post_release)
SHOULD_GRASP_CUBE        <= (over_cube AND at_cube_z AND NOT is_grasped AND NOT cube_lifted AND NOT high_clearance AND NOT barrier_active AND NOT over_box AND NOT at_drop_z AND NOT post_release)
SHOULD_LIFT_CUBE         <= (over_cube AND is_grasped AND NOT cube_lifted AND NOT high_clearance AND NOT barrier_active AND NOT over_box AND NOT post_release)
SHOULD_LIFT_OVER_BARRIER <= (over_cube AND is_grasped AND cube_lifted AND barrier_active AND NOT at_cube_z AND NOT high_clearance AND NOT over_box AND NOT at_drop_z AND NOT post_release)
SHOULD_MOVE_TO_BOX       <= (is_grasped AND cube_lifted AND NOT at_cube_z AND NOT over_box AND NOT at_drop_z AND NOT post_release) EXCEPT (is_grasped AND cube_lifted AND barrier_active AND NOT at_cube_z AND NOT high_clearance AND NOT over_box AND NOT at_drop_z AND NOT post_release)
SHOULD_LOWER_TO_BOX      <= (is_grasped AND over_box AND NOT over_cube AND NOT at_cube_z AND NOT at_drop_z AND NOT post_release)
SHOULD_RELEASE_IN_BOX    <= (is_grasped AND over_box AND at_drop_z AND NOT over_cube AND NOT at_cube_z AND NOT cube_lifted AND NOT high_clearance AND NOT post_release)
IS_TASK_COMPLETE         <= (over_box AND post_release AND NOT over_cube AND NOT at_cube_z AND NOT is_grasped AND NOT cube_lifted AND NOT high_clearance AND NOT at_drop_z)
```

---

## Citation & Preprint

If you use this codebase or the `.bfn` binary routing architecture in your research, please cite the Zenodo preprint:

```bibtex
@misc{MultiLayerBitFlipNet (MLBFpN),
  title  = {Multi Layered Bit-Flip Active Question Routing: Weightless, Gradient-Free Symbolic Control for Robotic Manipulation},
  author = {K.J.Rishikesh},
  year   = {2026},
  howpublished = {Zenodo},
  doi    = {10.5281/zenodo.25087568.}
}
```
