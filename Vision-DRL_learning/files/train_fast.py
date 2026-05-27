import os
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecTransposeImage, VecFrameStack
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from env import VisualCartPoleEnv

# ─────────────────────────────────────────────
# 1. HARDWARE OPTIMIZATION
# ─────────────────────────────────────────────
# Forces PyTorch to find the fastest CNN algorithms for your RTX 3050
torch.backends.cudnn.benchmark = True

LOG_DIR = "./logs/"
SAVE_DIR = "./checkpoints/"
# Changed the name so it doesn't crash trying to load your old 1-frame model!
MODEL_PATH = "./checkpoints/best_model_stacked.zip" 
RUN_NAME = "vision_drl_cartpole_stacked"

os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(SAVE_DIR, exist_ok=True)

# This wrapper is required for Windows Multi-Processing
def make_env():
    def _init():
        env = VisualCartPoleEnv()
        env = Monitor(env)
        return env
    return _init

# Windows requires multiprocessing code to be inside this block
if __name__ == "__main__":
    
    # ─────────────────────────────────────────────
    # 2. MULTI-PROCESSING & FRAME STACKING
    # ─────────────────────────────────────────────
    num_envs = 4  # Run 4 games simultaneously on your CPU
    print(f"Booting {num_envs} parallel environments with Frame Stacking...")
    
    # Build Training Environment
    train_env = SubprocVecEnv([make_env() for _ in range(num_envs)])
    train_env = VecFrameStack(train_env, n_stack=4)  # <-- THE MAGIC MEMORY UPGRADE
    train_env = VecTransposeImage(train_env)

    # Build Evaluation Environment (Must exactly match the training env)
    eval_env = SubprocVecEnv([make_env() for _ in range(1)]) 
    eval_env = VecFrameStack(eval_env, n_stack=4)    # <-- THE MAGIC MEMORY UPGRADE
    eval_env = VecTransposeImage(eval_env)

    # ─────────────────────────────────────────────
    # 3. I/O BOTTLENECK FIX
    # ─────────────────────────────────────────────
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=SAVE_DIR,
        log_path=LOG_DIR,
        eval_freq=50000 // num_envs,
        n_eval_episodes=5,
        deterministic=True,
        verbose=0
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=100000 // num_envs,
        save_path=SAVE_DIR,
        name_prefix=RUN_NAME
    )

    # ─────────────────────────────────────────────
    # 4. SMART LOAD / START
    # ─────────────────────────────────────────────
    if os.path.exists(MODEL_PATH):
        print(f"\n[INFO] Found existing Frame-Stacked brain at {MODEL_PATH}")
        print("[INFO] Resuming training (Graph will continue where it left off)...\n")
        model = PPO.load(
            MODEL_PATH,
            env=train_env,
            tensorboard_log=LOG_DIR,
            device="cuda"
        )
        reset_tb_graph = False
    else:
        print("\n[INFO] Starting a BRAND NEW Frame-Stacked training run...")
        print("[INFO] The AI can now see momentum!\n")
        model = PPO(
            "CnnPolicy", train_env, learning_rate=2.5e-4, n_steps=512,
            batch_size=64, n_epochs=4, gamma=0.99, gae_lambda=0.95,
            clip_range=0.1, verbose=1, tensorboard_log=LOG_DIR, device="cuda"
        )
        reset_tb_graph = True

    # ─────────────────────────────────────────────
    # 5. EXECUTION & GRACEFUL SHUTDOWN
    # ─────────────────────────────────────────────
    print("=" * 55)
    print(" TRAINING IN PROGRESS - PRESS CTRL+C TO PAUSE SAFELY")
    print("=" * 55)
    
    try:
        model.learn(
            total_timesteps=3_000_000,
            callback=[eval_callback, checkpoint_callback],
            tb_log_name=RUN_NAME,
            reset_num_timesteps=reset_tb_graph,
            progress_bar=True
        )
        model.save("vision_drl_cartpole_stacked_final")
        print("\nTraining fully complete!")
        
    except KeyboardInterrupt:
        # This catches the Ctrl+C command and saves before closing!
        print("\n\n[!] SHUTDOWN SIGNAL RECEIVED [!]")
        print("Saving emergency checkpoint to prevent data loss...")
        model.save(f"{SAVE_DIR}manual_pause_checkpoint_stacked.zip")
        print("Save complete. It is now safe to close the terminal.")
        
    finally:
        train_env.close()
        eval_env.close()