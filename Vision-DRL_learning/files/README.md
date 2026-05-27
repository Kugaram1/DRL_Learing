# Vision-DRL CartPole — Hands-On Project

A complete hands-on Vision-DRL project that teaches all the core concepts
needed for your final year project (robot navigation), using CartPole as
a simple, fast-to-train environment.

---

## Why CartPole?

Your final year project needs:
- Raw image input → CNN → policy → actions
- A reward signal
- An unknown dynamic environment

CartPole gives you all of that in minutes instead of hours, so you can
experiment freely before building the full robot simulator.

---

## The Key Difference from your Blue Tracker

| | Blue Tracker | This Project | Your FYP |
|---|---|---|---|
| AI input | 2 numbers | 84×84 pixels | 84×84 pixels |
| Policy | MlpPolicy | **CnnPolicy** | **CnnPolicy** |
| CNN | None | Built-in | Built-in or custom |
| Environment | Webcam | CartPole sim | Gazebo / PyBullet |
| Task | Track object | Balance pole | Navigate to goal |

The jump from this project to your FYP is mainly swapping CartPole
for a robot simulator.

---

## Folder Structure

```
vision_drl_cartpole/
├── env.py          ← VisualCartPoleEnv (84x84 pixel observations)
├── train.py        ← Train with CnnPolicy + TensorBoard logging
├── run.py          ← Load and visualise the trained agent
├── compare.py      ← Side-by-side: Vision-DRL vs Normal DRL
└── README.md
```

---

## Setup

```bash
pip install stable-baselines3[extra] gymnasium opencv-python numpy
```

---

## Step 1 — Train

```bash
python train.py
```

- Trains for 200,000 steps (~10-15 minutes on CPU)
- Saves best model to `checkpoints/best_model.zip`
- Watch training live with TensorBoard:

```bash
tensorboard --logdir ./logs/
```

Open `http://localhost:6006` in your browser.

---

## Step 2 — Run

```bash
python run.py
```

You will see a window showing **what the AI actually sees** — the raw
84×84 pixel image. Watch it decide LEFT or RIGHT purely from pixels.

---

## Step 3 — Compare Vision-DRL vs Normal DRL

```bash
python compare.py
```

Trains both agents and prints a performance comparison. This directly
shows you what the CNN costs in terms of training time and why it is
worth it for real-world tasks.

---

## How this connects to your Final Year Project

```
CartPole (this project)          Robot Navigation (your FYP)
─────────────────────────────    ──────────────────────────────────
Camera → 84x84 frame             Robot camera → 84x84 frame
CNN extracts features            CNN extracts features
PPO decides: left or right       PPO decides: forward / turn / stop
Reward: +1 per step alive        Reward: +reach goal, -collision
Episode ends: pole falls         Episode ends: reach goal or crash
Unknown: initial pole angle      Unknown: obstacle positions/speeds
```

The architecture is identical. Only the environment changes.

---

## Tips for your FYP

1. Start with PyBullet — easier to install than Gazebo
2. Use `CnnPolicy` exactly as in this project
3. Use `VecTransposeImage` — required for CnnPolicy in SB3
4. Add TensorBoard from day one — you need to see training curves
5. Train with at least 1M steps for robot navigation (much harder than CartPole)
6. Randomise obstacles during training to get "robust" in "robust navigation"
