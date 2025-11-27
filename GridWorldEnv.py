from typing import Optional
import numpy as np
import gymnasium as gym
from GridWorld import GridWorld
import pygame


class GridWorldEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(
        self,
        size: int = 5,
        render_mode: Optional[str] = None
    ):
        self.size = size
        self.core = GridWorld(grid_rows=size, grid_cols=size, fps=self.metadata["render_fps"])
        self.action_space = gym.spaces.Discrete(4)
        self.observation_space = gym.spaces.Dict({
            "agent": gym.spaces.Box(low=0, high=size-1, shape=(2,), dtype=np.int32),
            "target": gym.spaces.Box(low=0, high=size-1, shape=(2,), dtype=np.int32),
        })
        self.render_mode = render_mode


    def _get_obs(self):
        return {
            "agent": np.array(self.core.agent_pos, dtype=np.int32),
            "target": np.array(self.core.target_pos, dtype=np.int32)
        }

    def _get_info(self):
        agent = np.array(self.core.agent_pos)
        target = np.array(self.core.target_pos)
        distance = np.linalg.norm(agent - target)
        return {"distance": distance}

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self.prev_distance = self._get_info()["distance"]
        agent_pos, target_pos = self.core.reset()

        obs = self._get_obs()
        info = self._get_info()

        if self.render_mode:
            self.render()

        return obs, info

    def step(self, action):
        caught = self.core.perform_action(action)
        current_distance = self._get_info()["distance"]
        reward = 1 if caught else -0.1 * current_distance
        if current_distance < self.prev_distance:
            reward += 0.05  # small bonus for moving closer
        else:
            reward -= 0.01  # small penalty for moving away
        self.prev_distance = current_distance
        terminated = caught
        truncated = False
        obs = self._get_obs()
        info = self._get_info()
        if self.render_mode == "human":
            self.render()
        return obs, reward, terminated, truncated, info

    def render(self):
        if self.render_mode == "human":
            self.core.render()

    def close(self):
        self.core._process_events()
        pygame.quit()


# Register environment
gym.register(
    id="gymnasium_env/GridWorld-v0",
    entry_point=GridWorldEnv,
    max_episode_steps=300
)

if __name__ == "__main__":
    env = GridWorldEnv(size=5, render_mode="human")  # instantiate with rendering

    obs, info = env.reset()
    print("Initial Observation:", obs)
    print("Initial Info:", info)

    done = False
    while not done:
        action = env.action_space.sample()  # random action
        obs, reward, terminated, truncated, info = env.step(action)

        print(f"Action taken: {action}, Reward: {reward}, Terminated: {terminated}")
        print(f"Observation: {obs}")
        print(f"Info: {info}")

        done = terminated or truncated
        if done and terminated:
            print("Caught the butterfly! *-*")
        

    env.close()
