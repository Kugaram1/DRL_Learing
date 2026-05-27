import gymnasium as gym
import numpy as np
from gymnasium import spaces
import cv2


class VisualCartPoleEnv(gym.Env):
    """
    Vision-DRL CartPole Environment
    ================================
    This is your hands-on Vision-DRL project.

    The difference from normal CartPole:
      - Normal CartPole: AI gets 4 numbers (position, velocity, angle, angular velocity)
      - THIS environment: AI gets only a RAW PIXEL IMAGE — just like a real robot camera!

    The CNN inside CnnPolicy must learn to:
      1. See the pole from pixels
      2. Understand it is falling
      3. Decide to move left or right

    This is EXACTLY the same concept as your final year project,
    just without a physical robot simulator.
    """

    def __init__(self, render_mode=None):
        super().__init__()

        # Wrap the real CartPole internally
        self._env = gym.make("CartPole-v1", render_mode="rgb_array")

        # Image size fed to CNN (84x84 is standard in Vision-DRL literature)
        self.img_height = 84
        self.img_width = 84

        # Action space: 0 = push left, 1 = push right
        self.action_space = spaces.Discrete(2)

        # Observation space: raw pixel image (THIS is the Vision part)
        # Shape: (height, width, channels) — standard for CnnPolicy
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(self.img_height, self.img_width, 3),
            dtype=np.uint8
        )

        self.step_count = 0
        self.max_steps = 500

    def _get_obs(self):
        """
        Grab the rendered frame and resize it to 84x84.
        This becomes the 'camera image' the AI sees.
        """
        frame = self._env.render()                                     # Raw RGB frame (~400x600)
        frame = cv2.resize(frame, (self.img_width, self.img_height))   # Resize to 84x84
        return frame.astype(np.uint8)

    def reset(self, seed=None):
        super().reset(seed=seed)
        self._env.reset(seed=seed)
        self.step_count = 0
        obs = self._get_obs()
        return obs, {}

    def step(self, action):
        self.step_count += 1

        # Step the real CartPole environment
        _, reward, terminated, truncated, info = self._env.step(action)

        # Get the pixel observation
        obs = self._get_obs()

        # End episode after max steps even if not fallen
        if self.step_count >= self.max_steps:
            truncated = True

        return obs, reward, terminated, truncated, info

    def close(self):
        self._env.close()
