import os
import cv2
import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecTransposeImage, VecFrameStack
from stable_baselines3.common.monitor import Monitor
from env import VisualCartPoleEnv

def make_env():
    env = VisualCartPoleEnv()
    env = Monitor(env)
    return env

def run_episode(model):
    # 1. Rebuild the exact 4-frame memory environment
    vec_env = DummyVecEnv([make_env])
    vec_env = VecFrameStack(vec_env, n_stack=4)  # <-- Memory added
    vec_env = VecTransposeImage(vec_env)

    obs = vec_env.reset()
    total_reward = 0
    steps = 0
    done = False

    print("Running episode... Press Q in the OpenCV window to quit early.")

    while not done:
        # Predict action deterministically (Test Mode)
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, dones, info = vec_env.step(action)
        
        total_reward += reward[0]
        steps += 1

        # 2. Extract the newest frame from the stack
        # obs shape is (1, 12, 84, 84). The last 3 channels are the most recent RGB frame.
        latest_frame = obs[0, -3:, :, :].transpose(1, 2, 0)
        
        if latest_frame.dtype != np.uint8:
            latest_frame = (latest_frame * 255).astype(np.uint8)

        # Upscale for visibility
        ai_view_big = cv2.resize(latest_frame, (336, 336), interpolation=cv2.INTER_NEAREST)
        ai_view_bgr = cv2.cvtColor(ai_view_big, cv2.COLOR_RGB2BGR)

        cv2.putText(ai_view_bgr, "AI Vision (Most Recent Frame of Stack)",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(ai_view_bgr, f"Action: {'LEFT' if action[0]==0 else 'RIGHT'}  Step: {steps}",
                    (8, 316), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (50, 255, 50), 1)

        cv2.imshow("Stacked Vision Test", ai_view_bgr)

        done = dones[0] 
        
        if cv2.waitKey(30) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()
    vec_env.close()
    return total_reward, steps

if __name__ == "__main__":
    print("=" * 55)
    print("     FRAME-STACKED VISION CARTPOLE — RUN MODE")
    print("=" * 55)

    model_path = model_path = "vision_drl_cartpole_stacked_final.zip"
    
    if not os.path.exists(model_path):
        print(f"ERROR: Cannot find {model_path}!")
        exit(1)

    model = PPO.load(model_path)
    print("Momentum-aware model loaded successfully!\n")

    scores = []
    for episode in range(1, 6):
        print(f"Episode {episode}/5 ...")
        reward, steps = run_episode(model)
        scores.append(steps)
        print(f"  Survived {steps} steps | Total reward: {reward:.1f}")

    print(f"\nAverage survival: {np.mean(scores):.0f} steps")
    print(f"Best episode    : {max(scores)} steps\n")