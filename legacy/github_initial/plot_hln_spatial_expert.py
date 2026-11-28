import numpy as np
import scanpy as sc
import matplotlib.pyplot as plt

gate = np.load("analysis/HLN/gate_weights.npy")

adata = sc.read_h5ad("data/HLN/adata_RNA.h5ad")
coords = adata.obsm["spatial"]

n = min(coords.shape[0], gate.shape[0])
coords = coords[:n]
gate = gate[:n]

fig, axes = plt.subplots(1, 3, figsize=(12, 4))

for expert_id in range(3):

    sca = axes[expert_id].scatter(
        coords[:,0],
        coords[:,1],
        c=gate[:, expert_id],
        cmap="viridis",
        s=8
    )

    axes[expert_id].invert_yaxis()
    axes[expert_id].set_title(f"Expert {expert_id}")

    plt.colorbar(
        sca,
        ax=axes[expert_id],
        fraction=0.046,
        pad=0.04
    )

plt.tight_layout()

plt.savefig(
    "analysis/HLN/spatial_expert_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Saved: analysis/HLN/spatial_expert_distribution.png")