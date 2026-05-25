import cv2
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
import time

class WebcamTrackerEnv(gym.Env):
    """A custom RL environment that uses your laptop webcam to track a BLUE object."""
    def __init__(self):
        super().__init__()
        
        # Action Space: 0=Left, 1=Right, 2=Up, 3=Down, 4=Stay
        self.action_space = spaces.Discrete(5)
        
        # Observation Space: The X and Y distance from the center of our virtual box to the blue object
        self.observation_space = spaces.Box(low=-640, high=640, shape=(2,), dtype=np.float32)
        
        # Initialize Webcam
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # Virtual Camera Box starting position (Center of screen)
        self.box_x = 320
        self.box_y = 240
        self.box_size = 150
        
        # Speed of the virtual camera
        self.speed = 20 
        
    def find_blue_object(self, frame):
        """Uses OpenCV to find the X, Y coordinates of a blue object."""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Define color range for BLUE (Hue 100 to 140)
        lower_blue = np.array([100, 120, 70])
        upper_blue = np.array([140, 255, 255])
        
        # We only need one mask for blue!
        mask = cv2.inRange(hsv, lower_blue, upper_blue)
        
        # Find the center of the blue blob
        M = cv2.moments(mask)
        if M["m00"] > 500: # If enough blue is detected
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])
            return cX, cY
        return None

    def reset(self, seed=None):
        """Called at the start of a new episode."""
        self.box_x = 320
        self.box_y = 240
        # Read a frame to get initial state
        ret, frame = self.cap.read()
        frame = cv2.flip(frame, 1) # Mirror image
        
        target = self.find_blue_object(frame)
        if target:
            obs = np.array([target[0] - self.box_x, target[1] - self.box_y], dtype=np.float32)
        else:
            obs = np.array([0.0, 0.0], dtype=np.float32)
            
        return obs, {}

    def step(self, action):
        """The core RL loop. AI picks an action, we calculate reward."""
        # 1. Apply Action (Move the box)
        if action == 0: self.box_x -= self.speed # Left
        if action == 1: self.box_x += self.speed # Right
        if action == 2: self.box_y -= self.speed # Up
        if action == 3: self.box_y += self.speed # Down
        
        # Keep box inside screen bounds
        self.box_x = np.clip(self.box_x, self.box_size//2, 640 - self.box_size//2)
        self.box_y = np.clip(self.box_y, self.box_size//2, 480 - self.box_size//2)

        # 2. Get new Webcam Frame
        ret, frame = self.cap.read()
        frame = cv2.flip(frame, 1)
        target = self.find_blue_object(frame)
        
        # 3. Calculate State and Reward
        reward = 0.0
        terminated = False
        
        if target:
            # Distance from center of box to the blue object
            dist_x = target[0] - self.box_x
            dist_y = target[1] - self.box_y
            obs = np.array([dist_x, dist_y], dtype=np.float32)
            
            # Reward Math: If distance is small (inside the box), give positive reward
            distance = np.sqrt(dist_x**2 + dist_y**2)
            if distance < (self.box_size / 2):
                reward = 1.0  # Good! It is tracking!
            else:
                reward = -0.1 # Bad! It is drifting away.
                
            # Draw visuals for the user (Changed to Blue)
            cv2.circle(frame, (target[0], target[1]), 10, (255, 0, 0), -1)
        else:
            # No blue object found
            obs = np.array([0.0, 0.0], dtype=np.float32)
            reward = -0.5
        
        # Draw the AI's Virtual Camera Box
        top_left = (int(self.box_x - self.box_size//2), int(self.box_y - self.box_size//2))
        bottom_right = (int(self.box_x + self.box_size//2), int(self.box_y + self.box_size//2))
        cv2.rectangle(frame, top_left, bottom_right, (0, 255, 0), 3)
        
        # Show the camera feed live
        cv2.imshow("DRL AI Training - Hold up a BLUE Object!", frame)
        cv2.waitKey(1) # Required to update the OpenCV window

        return obs, reward, terminated, False, {}

    def close(self):
        self.cap.release()
        cv2.destroyAllWindows()

# ==========================================
# Main Training & Testing Script
# ==========================================
if __name__ == "__main__":
    env = WebcamTrackerEnv()
    
    print("--- STARTING TRAINING ---")
    print("Please hold a bright BLUE object in front of the webcam and move it around slowly.")
    print("The AI will learn to follow it. (Training takes about 2-3 minutes).")
    
    # We use PPO (Proximal Policy Optimization), a very stable RL algorithm
    model = PPO("MlpPolicy", env, verbose=1, learning_rate=0.001)
    
    # Train for 2000 frames
    model.learn(total_timesteps=2000) 
    
    # Save the model after training so we can run it later without retraining!
    model.save("macbook_blue_tracker")
    
    print("--- TRAINING COMPLETE ---")
    
    print("--- STARTING TESTING ---")
    print("Now the AI is in control. Move the blue object, and the green box should follow it!")
    
    obs, info = env.reset()
    for i in range(1000):
        # The AI predicts the best move based on what it learned
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        time.sleep(0.05) # Slow it down so we can see it act
        
    env.close()