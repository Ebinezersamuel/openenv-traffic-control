import matplotlib.pyplot as plt

def plot_queues(queues):
    ns = [q[0] for q in queues]
    ew = [q[1] for q in queues]
    plt.plot(ns, label="North-South Queue")
    plt.plot(ew, label="East-West Queue")
    plt.xlabel("Time Step")
    plt.ylabel("Vehicles in Queue")
    plt.title("Traffic Queues Over Time")
    plt.legend()
    plt.tight_layout()
    plt.show()