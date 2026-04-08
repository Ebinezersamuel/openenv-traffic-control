from environment import TrafficIntersectionEnv
from grader import grade_traffic_env, evaluate_episode  # If you want more metrics

for task in ["easy", "medium", "hard"]:
    env = TrafficIntersectionEnv(task=task)
    obs, _ = env.reset()
    rewards = []
    queues = []
    actions = []
    done = False
    while not done:
        action = 0  # or replace with a np.random.choice([0, 1]) for non-trivial baseline
        obs, reward, done, _, info = env.step(action)
        # If your obs is a Pydantic object, convert to list/array for grader
        queues.append([obs.ns_queue, obs.ew_queue, int(obs.ns_emergency), int(obs.ew_emergency)])
        actions.append(action)
        rewards.append(reward)
    metrics = evaluate_episode(rewards, queues, actions)
    final_score = grade_traffic_env(rewards, env.emergencies_prioritized, task=task)
    print(f"Task {task}: Score {final_score:.3f} | Avg queue: {metrics['average_queue_length']:.2f} | Emergencies handled: {metrics['emergency_vehicles_prioritized']}")