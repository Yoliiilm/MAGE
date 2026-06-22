import argparse
import numpy as np
import scanpy as sc
from sklearn.neighbors import NearestNeighbors


parser = argparse.ArgumentParser()
parser.add_argument("--h5ad", required=True)
parser.add_argument("--label", required=True)
parser.add_argument("--save", required=True)
parser.add_argument("--k", type=int, default=6)
args = parser.parse_args()

labels = np.loadtxt(args.label, dtype=int)

adata = sc.read_h5ad(args.h5ad)
adata.var_names_make_unique()

coords = adata.obsm["spatial"]

n = min(len(labels), coords.shape[0])
labels = labels[:n]
coords = coords[:n]

nbrs = NearestNeighbors(n_neighbors=args.k + 1).fit(coords)
idx = nbrs.kneighbors(return_distance=False)

scores = []

for i in range(len(labels)):
    neighbors = idx[i][1:]
    score = np.mean(labels[neighbors] == labels[i])
    scores.append(score)

scores = np.array(scores)

with open(args.save, "w") as f:
    f.write("Spatial Consistency Analysis\n")
    f.write("============================\n")
    f.write(f"Label file: {args.label}\n")
    f.write(f"H5AD file: {args.h5ad}\n")
    f.write(f"Number of spots: {len(labels)}\n")
    f.write(f"K neighbors: {args.k}\n\n")

    f.write("Overall Spatial Consistency\n")
    f.write(f"Mean: {scores.mean():.4f}\n")
    f.write(f"Std: {scores.std():.4f}\n")
    f.write(f"Min: {scores.min():.4f}\n")
    f.write(f"Max: {scores.max():.4f}\n\n")

    f.write("Cluster-wise Spatial Consistency\n")
    for c in sorted(np.unique(labels)):
        mask = labels == c
        f.write(f"Cluster {c}: {scores[mask].mean():.4f} | n={mask.sum()}\n")

print(f"Saved: {args.save}")
print(f"Mean spatial consistency: {scores.mean():.4f}")