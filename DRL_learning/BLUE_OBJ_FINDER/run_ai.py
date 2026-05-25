import cv2
import time
from stable_baselines3 import PPO
from webcam_drl import WebcamTrackerEnv # Imports your environment from your other file

print("--- LOADING TRAINED AI ---")

# 1. Setup the environment
env = WebcamTrackerEnv()

# 2. Load the saved brain from your hard drive
# Stable Baselines3 automatically looks for the .zip extension
model = PPO.load("macbook_blue_tracker")

print("--- STARTING INFERENCE (NO TRAINING) ---")
print("Move the BLUE object. Press Ctrl+C in the terminal to stop.")

# 3. Get the starting frame
obs, info = env.reset()

# 4. Run the loop forever
try:
    while True:
        # Ask the trained model what to do based on the current camera view
        action, _states = model.predict(obs, deterministic=True)
        
        # Take that action in the environment (move the green box)
        obs, reward, terminated, truncated, info = env.step(action)
        
        # Slight delay to match a smooth 20-30 FPS camera speed
        time.sleep(0.05) 

except KeyboardInterrupt:
    # This safely shuts down the camera if you press Ctrl+C
    print("\nShutting down AI...")
    env.close()