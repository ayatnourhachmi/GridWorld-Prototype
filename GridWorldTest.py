from stable_baselines3 import DQN
from GridWorldEnv import GridWorldEnv

def main():
    # Create environment (make sure render_mode supports human rendering)
    env = GridWorldEnv(size=5, render_mode="human")

    # Load the trained model
    model = DQN.load("dqn_gridworld.zip")

    # Reset env (Gymnasium API returns obs, info)
    obs, info = env.reset()


    done = False
    while not done:
        # Predict action from observation only
        action, _states = model.predict(obs, deterministic=True)

        action = int(action)

        # Take step in environment
        obs, reward, terminated, truncated, info = env.step(action)

        # Print info
        print(f"Action: {action}, Reward: {reward}, Terminated: {terminated}")
        print(f"Observation: {obs}")
        print(f"Info: {info}")

        done = terminated or truncated

    print("Caught the butterfly! *-*")

    env.close()

if __name__ == "__main__":
    main()
