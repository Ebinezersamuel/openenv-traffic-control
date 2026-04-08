import numpy as np

def evaluate_episode(episode_rewards, episode_queues, episode_actions):
    """
    Returns a dict with grader metrics.
    """
    avg_queue_length = np.mean([sum(q[:2]) for q in episode_queues])  # only queue, not emergencies
    num_emergency_passes = sum([
        (a == 0 and obs[2]) or (a == 1 and obs[3])
        for obs, a in zip(episode_queues, episode_actions)
    ])
    return {
        "average_queue_length": avg_queue_length,
        "emergency_vehicles_prioritized": num_emergency_passes,
    }

def grade_traffic_env(episode_rewards, emergency_successes, task="easy"):
    """
    Given the list of rewards for a rollout and # of emergencies handled, compute a final score (0-1).
    """
    if task == "easy":
        baseline_min = -150
        baseline_max = 50
    elif task == "medium":
        baseline_min = -400
        baseline_max = 80
    else:  # hard
        baseline_min = -1000
        baseline_max = 120

    # Normalized cumulative reward
    cumulative = sum(episode_rewards)
    reward_score = (cumulative - baseline_min) / (baseline_max - baseline_min)
    reward_score = min(max(reward_score, 0.0), 1.0)

    # Emergency success score
    min_emergencies = 1 if task == 'easy' else 3 if task == 'medium' else 5
    emergency_score = min(1.0, emergency_successes / (min_emergencies + 1))

    # Aggregate score
    return 0.7 * reward_score + 0.3 * emergency_score