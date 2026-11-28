import os
import numpy as np
import matplotlib.pyplot as plt

datasets = ["HLN", "MB"]

for ds in datasets:
    gate_path = f"analysis/{ds}/gate_weights.npy"
    if not os.path.exists(gate_path):
        print(f"Missing: {gate_path}")
        continue

    gate = np.load(gate_path)
    usage_mean = gate.mean(axis=0)
    usage_std = gate.std(axis=0)

    x = np.arange(gate.shape[1])

    plt.figure(figsize=(5, 4))
    plt.bar(x, usage_mean, yerr=usage_std, capsize=5)
    plt.xticks(x, [f"Expert {i}" for i in x])
    plt.ylabel("Average gate weight")
    plt.title(f"{ds} Expert Usage Frequency")

    for i, v in enumerate(usage_mean):
        plt.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(f"analysis/{ds}/expert_usage.png", dpi=300)
    plt.close()

    print(f"{ds}: saved analysis/{ds}/expert_usage.png")
    print("mean:", usage_mean)
    print("std:", usage_std)