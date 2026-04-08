import numpy as np

class RandomTrafficAgent:
    def __init__(self, env):
        self.env = env

    def act(self, obs):
        # Prioritize emergency if present
        if obs[2]:  # NS emergency
            return 0
        elif obs[3]:  # EW emergency
            return 1
        return np.random.choice([0,1])