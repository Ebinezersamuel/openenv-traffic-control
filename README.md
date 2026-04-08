# OpenEnv RL Traffic Control 🚦

A custom reinforcement learning environment for traffic signal control at a 4-way intersection, created for the Meta & Hugging Face OpenEnv AI Hackathon.

## Overview

- **RL environment** that simulates realistic vehicle queues and emergency vehicle arrivals at an intersection.
- **Scoring system (grader):** Rewards for minimizing wait times and quickly prioritizing emergency vehicles.
- **Visualization:** Line plots show the evolution of traffic queues over time.
- **Plug-and-play:** Ready for your custom RL agents, or use/extend the baseline provided.

## Quickstart

```bash
python -m venv .env
.env\Scripts\activate
pip install -r requirements.txt
python test_environment.py
```

## Files

| File                | Purpose                                  |
|---------------------|------------------------------------------|
| environment.py      | RL environment (Gymnasium-compatible)    |
| grader.py           | Evaluation/scoring functions             |
| traffic_agent.py    | Sample agent logic                       |
| test_environment.py | Runs experiments and prints results      |
| visualize.py        | Plots traffic queue lengths over time    |
| README.md           | This document                            |
| requirements.txt    | Python dependencies                      |
| traffic_queues.png  | Example queue visualization output       |

## Example Output

```
Episode finished: {'average_queue_length': 9.49, 'emergency_vehicles_prioritized': 12}
```

## Example Visualization

![Traffic Queue Plot](traffic_queues.png)

- **Blue:** North-South queue
- **Orange:** East-West queue
- Lower values = better agent performance!

## Try It Yourself

- Modify `traffic_agent.py` for smarter traffic control.
- Plug in your own RL agent to beat the baseline!
- Visualize new results using `visualize.py`.

## License

MIT

---

*Created for OpenEnv. Questions welcome!*