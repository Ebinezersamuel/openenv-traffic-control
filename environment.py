import numpy as np
import gymnasium as gym
from gymnasium import spaces
from models import TrafficObservation, TrafficAction, TrafficReward

class TrafficIntersectionEnv(gym.Env):
    """
    4-way intersection traffic control environment.
    Action: which light to keep green (N-S or E-W).
    Observation: queue lengths, emergency vehicle presence.
    """

    def __init__(self, max_queue=10, max_steps=100, task="easy"):
        super().__init__()
        self.task = task

        # Configure according to task difficulty
        if task == "easy":
            self.max_queue = 6
            self.emergency_prob = 0.01
            self.arrival_max = 2
            self.max_steps = 50
        elif task == "medium":
            self.max_queue = 10
            self.emergency_prob = 0.03
            self.arrival_max = 3
            self.max_steps = 80
        else:  # hard
            self.max_queue = 15
            self.emergency_prob = 0.08
            self.arrival_max = 4
            self.max_steps = 100

        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Box(
            low=0, high=self.max_queue, shape=(4,), dtype=np.int32
        )
        self.current_step = 0
        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.ns_queue = int(np.random.randint(1, self.max_queue // 2))
        self.ew_queue = int(np.random.randint(1, self.max_queue // 2))
        self.ns_emergency = bool(np.random.choice([0, 1], p=[1 - self.emergency_prob, self.emergency_prob]))
        self.ew_emergency = bool(np.random.choice([0, 1], p=[1 - self.emergency_prob, self.emergency_prob]))
        self.current_step = 0
        self.emergencies_prioritized = 0  # Track emergency response count
        obs = self._get_obs_model()
        return obs, {}

    def step(self, action):
        # Convert action if passed as integer for gym compatibility
        if isinstance(action, int):
            action = TrafficAction(direction=action)
        elif isinstance(action, np.integer):
            action = TrafficAction(direction=int(action))
        assert isinstance(action, TrafficAction)

        # Apply action
        emergency_prioritized = False
        vehicles_pass = 2 + int(
            (action.direction == 0 and self.ns_emergency) or (action.direction == 1 and self.ew_emergency)
        )
        if action.direction == 0:
            if self.ns_emergency:
                emergency_prioritized = True
            self.ns_queue = max(0, self.ns_queue - vehicles_pass)
        else:
            if self.ew_emergency:
                emergency_prioritized = True
            self.ew_queue = max(0, self.ew_queue - vehicles_pass)

        # Track emergencies handled
        if emergency_prioritized:
            self.emergencies_prioritized += 1

        # New cars arrive
        self.ns_queue = min(self.max_queue, self.ns_queue + int(np.random.randint(0, self.arrival_max)))
        self.ew_queue = min(self.max_queue, self.ew_queue + int(np.random.randint(0, self.arrival_max)))

        # Emergency vehicles possibly arrive
        self.ns_emergency = bool(np.random.choice([0, 1], p=[1 - self.emergency_prob, self.emergency_prob]))
        self.ew_emergency = bool(np.random.choice([0, 1], p=[1 - self.emergency_prob, self.emergency_prob]))

        # Reward: negative queue sum (smaller queues = better), bonus for moving emergency
        reward_val = - (self.ns_queue + self.ew_queue)
        if emergency_prioritized:
            reward_val += 5

        reward = TrafficReward(reward=reward_val)
        self.current_step += 1
        terminated = self.current_step >= self.max_steps
        obs = self._get_obs_model()
        done = terminated

        return obs, reward.reward, done, False, {"reward_obj": reward}

    def _get_obs_model(self):
        return TrafficObservation(
            ns_queue=self.ns_queue,
            ew_queue=self.ew_queue,
            ns_emergency=self.ns_emergency,
            ew_emergency=self.ew_emergency
        )

    def state(self):
        """
        Return the current state of the environment as a dict.
        This is required by the OpenEnv spec.
        """
        return {
            "current_step": self.current_step,
            "ns_queue": self.ns_queue,
            "ew_queue": self.ew_queue,
            "ns_emergency": self.ns_emergency,
            "ew_emergency": self.ew_emergency
        }