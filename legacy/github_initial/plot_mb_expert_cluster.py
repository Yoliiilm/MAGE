import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

gate = np.load("analysis/MB/gate_weights.npy")
expert_ids = gate.argmax(axis=1)

clusters = pd.read_csv("data/Mouse_Brain/MB_cluster.txt", header=None).iloc[:, 0].values

n = min(len(clusters), len(expert_ids))
clusters = clusters[:n]
expert_ids = expert_ids[:n]

cross_tab = pd.crosstab(clusters, expert_ids)
ratio = cross_tab.div(cross_tab.sum(axis=1), axis=0)

ratio.to_csv("analysis/MB/expert_cluster_ratio.txt", sep="\t")

plt.figure(figsize=(7, 9))
sns.heatmap(
    ratio,
    annot=True,
    cmap="Reds",
    fmt=".2f",
    cbar_kws={"label": "Routing Proportion"}
)
plt.xlabel("Expert ID")
plt.ylabel("MB Cluster")
plt.title("Expert Specialization by Cluster (Mouse Brain)")
plt.tight_layout()
plt.savefig("analysis/MB/expert_cluster_heatmap.png", dpi=300)
plt.close()

print("Saved: analysis/MB/expert_cluster_heatmap.png")
print(ratio.round(3))