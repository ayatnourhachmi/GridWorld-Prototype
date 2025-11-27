from stable_baselines3 import DQN
from stable_baselines3.common.env_util import make_vec_env
from GridWorldEnv import GridWorldEnv

def main():
    # 1. Create your environment
    # Use make_vec_env to create a vectorized environment (even if 1 env) for compatibility
    env = make_vec_env(lambda: GridWorldEnv(size=5, render_mode=None), n_envs=1)

    # 2. Create the model - DQN with default MLP policy
    model = DQN('MultiInputPolicy', env, verbose=1)

    # 3. Train the agent
    model.learn(total_timesteps=100_000)  # Adjust timesteps based on your needs

    # 4. Save the trained model
    model.save("dqn_gridworld")


if __name__ == "__main__":
    main()
