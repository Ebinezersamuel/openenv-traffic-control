import os
import json
from environment import TrafficIntersectionEnv
from grader import grade_traffic_env, evaluate_episode

API_BASE_URL = os.environ.get("API_BASE_URL")
MODEL_NAME = os.environ.get("MODEL_NAME")
HF_TOKEN = os.environ.get("HF_TOKEN")

def to_py(obj):
    """Convert obs/arrays/objects to python native types for JSON logging."""
    if hasattr(obj, "model_dump"):         # Pydantic v2+
        return obj.model_dump()
    elif hasattr(obj, "dict"):             # Pydantic v1 fallback
        return obj.dict()
    elif hasattr(obj, "tolist"):
        return obj.tolist()
    elif hasattr(obj, "__dict__"):
        return dict(obj)
    return obj

def main():
    results = []
    print('[START] ' + json.dumps({"tasks": ["easy", "medium", "hard"], "model": MODEL_NAME}))
    for task in ["easy", "medium", "hard"]:
        env = TrafficIntersectionEnv(task=task)
        obs, _ = env.reset()
        rewards, queues, actions = [], [], []
        done = False
        step_idx = 0
        emergencies_prioritized = 0
        while not done:
            action = 0  # Replace with agent(model_call(...)) for LLM agent
            obs, reward, done, _, info = env.step(action)
            obs_py = to_py(obs)
            queues.append([obs_py['ns_queue'], obs_py['ew_queue'], obs_py['ns_emergency'], obs_py['ew_emergency']])
            actions.append(action)
            emergencies_prioritized += int((obs_py['ns_emergency'] and action == 0) or
                                           (obs_py['ew_emergency'] and action == 1))
            print('[STEP] ' + json.dumps({
                "task": task,
                "step": step_idx,
                "obs": obs_py,
                "action": action,
                "reward": reward
            }))
            rewards.append(reward)
            step_idx += 1
        # Grade and normalize score
        score = grade_traffic_env(rewards, emergencies_prioritized, task=task)
        score = float(max(0.0, min(1.0, score)))  # Clamp [0,1]
        metrics = {
            "average_queue_length": sum([sum(q[:2]) for q in queues]) / len(queues),
            "emergency_vehicles_prioritized": emergencies_prioritized
        }
        results.append({"task": task, "score": score, "metrics": metrics})
    print('[END] ' + json.dumps({"results": results}))

if __name__ == "__main__":
    main()