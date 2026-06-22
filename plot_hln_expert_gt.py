import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

gate = np.load("analysis/HLN/gate_weights.npy")
labels = np.loadtxt("data/HLN/GT_labels.txt", dtype=int)

dominant = gate.argmax(axis=1)

# 如果长度不一致，自动截齐
n = min(len(labels), len(dominant))
labels = labels[:n]
dominant = dominant[:n]

label_ids = sorted(np.unique(labels))
expert_ids = sorted(np.unique(dominant))

table = pd.DataFrame(
    0,
    index=label_ids,
    columns=expert_ids
)

for lab, exp in zip(labels, dominant):
    table.loc[lab, exp] += 1

# 行归一化：每个GT label内部，各expert占比
prop = table.div(table.sum(axis=1), axis=0).fillna(0)

plt.figure(figsize=(6, 6))
plt.imshow(prop.values, aspect="auto", cmap="Reds", vmin=0, vmax=1)

plt.colorbar(label="Routing proportion")
plt.xticks(
    range(len(expert_ids)),
    [f"Expert {i}" for i in expert_ids]
)
plt.yticks(
    range(len(label_ids)),
    [str(i) for i in label_ids]
)

plt.xlabel("Expert ID")
plt.ylabel("GT Label")
plt.title("Expert Specialization by Biological Region (HLN)")

for i in range(prop.shape[0]):
    for j in range(prop.shape[1]):
        plt.text(j, i, f"{prop.values[i, j]:.2f}",
                 ha="center", va="center", fontsize=8)

plt.tight_layout()
plt.savefig("analysis/HLN/expert_gt_heatmap.png", dpi=300)
plt.close()

print("Saved: analysis/HLN/expert_gt_heatmap.png")
print(prop)