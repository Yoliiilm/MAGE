from pathlib import Path
import json
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from scipy import sparse
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics.cluster import contingency_matrix

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
OLD = ROOT.parent / "revision_source"

OUT = ROOT / "final_audit" / "marker_comparison_final"
OUT.mkdir(parents=True, exist_ok=True)

MAGE_TAG = "HLN_mage_gat_moe_E3_c0.500_d0.000_s2024"
PRAGA_TAG = "HLN_praga_gcn_mlp_E0_c0.000_d0.000_s2024"

adata = sc.read_h5ad(
    PROJECT / "Data" / "HLN" / "adata_RNA.h5ad"
)

ref = np.loadtxt(
    PROJECT / "Data" / "HLN" / "GT_labels.txt",
    dtype=int
).reshape(-1)

ids = np.asarray(adata.obs_names.astype(str))

assert adata.obs_names.is_unique
assert len(ids) == len(ref)

def align_prediction(pred, saved_ids):

    pred = np.asarray(pred).reshape(-1)
    saved_ids = np.asarray(saved_ids).astype(str)

    assert len(pred) == len(saved_ids)
    assert len(np.unique(saved_ids)) == len(saved_ids)
    assert set(ids) == set(saved_ids)

    return pd.Series(
        pred, index=saved_ids
    ).loc[ids].to_numpy()

def load_formal(folder, tag):

    with np.load(
        folder / "embeddings" / (tag + ".npz"),
        allow_pickle=False
    ) as f:

        saved_ids = f["spot_ids"]

        pred = np.loadtxt(
            folder / "labels" / (tag + ".txt"),
            dtype=int
        )

    return align_prediction(pred, saved_ids)

predictions = {}

predictions["MAGE"] = load_formal(
    ROOT / "results",
    MAGE_TAG
)

predictions["PRAGA"] = load_formal(
    OLD / "revision_results",
    PRAGA_TAG
)

sg = OLD / "completion_20261124" / "SpatialGlue_HLN_s2024"

with open(sg / "COMPLETED.json", encoding="utf-8-sig") as f:
    sg_meta = json.load(f)

print("SpatialGlue metadata:")
print(json.dumps(sg_meta, indent=2))

with np.load(
    sg / "outputs.npz", allow_pickle=False
) as f:

    print("SpatialGlue NPZ keys:", f.files)

    predictions["SpatialGlue"] = align_prediction(
        f["prediction"],
        f["spot_ids"]
    )

print("\n===== ALIGNMENT CHECK =====")

for method, pred in predictions.items():

    assert len(pred) == adata.n_obs
    assert len(np.unique(pred)) == 10

    print(
        method,
        "spots:", len(pred),
        "clusters:", len(np.unique(pred)),
        "ARI:", adjusted_rand_score(ref, pred)
    )

adata.var_names_make_unique()

sc.pp.filter_genes(adata, min_cells=3)
sc.pp.normalize_total(adata, target_sum=10000)
sc.pp.log1p(adata)

groups = {
    "B-cell-associated": [
        "CXCL13", "CR2", "CD22", "CLU"
    ],
    "T-cell/immune-associated": [
        "CCL21", "TRBC1", "TRBC2", "TRAC"
    ],
    "Endothelial-associated": [
        "CLEC4G", "CCL14", "STAB2", "CLEC4M"
    ],
    "Adipocyte-associated": [
        "ADIPOQ", "PLIN1", "FABP4", "LPL"
    ],
    "Smooth-muscle-associated": [
        "CNN1", "MYH11", "DES", "MYL9"
    ]
}

genes = [
    g for values in groups.values()
    for g in values
]

missing = [
    g for g in genes
    if g not in adata.var_names
]

assert not missing, f"Missing genes: {missing}"

X = adata[:, genes].X

if sparse.issparse(X):
    X = X.toarray()

domains = np.unique(ref)
mapping_rows = []
expression_rows = []
aligned = {}
means = {}
fractions = {}

def match_domains(pred, reference, method):

    p_labels = np.unique(pred)
    r_labels = np.unique(reference)

    cm = pd.crosstab(
        pd.Series(pred, name="prediction"),
        pd.Series(reference, name="reference")
    ).reindex(
        index=p_labels,
        columns=r_labels,
        fill_value=0
    )

    ri, ci = linear_sum_assignment(-cm.to_numpy())

    mapping = {
        p_labels[i]: r_labels[j]
        for i, j in zip(ri, ci)
    }

    mapped = np.array([
        mapping[p] for p in pred
    ])

    for i, j in zip(ri, ci):

        overlap = int(cm.iloc[i, j])

        mapping_rows.append({
            "method": method,
            "original_cluster": p_labels[i],
            "matched_reference_domain": r_labels[j],
            "overlap_spots": overlap,
            "cluster_size": int(cm.iloc[i].sum()),
            "overlap_fraction": (
                overlap / cm.iloc[i].sum()
            )
        })

    return mapped

for method, pred in predictions.items():

    labels = match_domains(pred, ref, method)
    aligned[method] = labels

    mean_matrix = []
    fraction_matrix = []

    for domain in domains:

        mask = labels == domain
        subset = X[mask]

        assert mask.sum() > 0

        mean = subset.mean(axis=0)
        fraction = (subset > 0).mean(axis=0)

        mean_matrix.append(mean)
        fraction_matrix.append(fraction)

        for i, gene in enumerate(genes):

            expression_rows.append({
                "method": method,
                "reference_matched_domain": domain,
                "gene": gene,
                "n_spots": int(mask.sum()),
                "mean_log_expression": float(mean[i]),
                "fraction_detected": float(fraction[i])
            })

    means[method] = np.asarray(mean_matrix)
    fractions[method] = np.asarray(fraction_matrix)

pd.DataFrame(mapping_rows).to_csv(
    OUT / "cluster_matching.csv",
    index=False
)

pd.DataFrame(expression_rows).to_csv(
    OUT / "marker_expression_comparison.csv",
    index=False
)

pd.DataFrame({
    "spot_id": ids,
    "reference": ref,
    **aligned
}).to_csv(
    OUT / "aligned_domains.csv",
    index=False
)

# Shared gene-wise scaling across all methods.

combined = np.concatenate(
    list(means.values()), axis=0
)

lo = combined.min(axis=0)
hi = combined.max(axis=0)

denominator = np.where(
    hi > lo, hi - lo, 1
)

scaled = {
    method: (matrix - lo) / denominator
    for method, matrix in means.items()
}

methods = ["MAGE", "PRAGA", "SpatialGlue"]

fig, axes = plt.subplots(
    3, 1,
    figsize=(15, 12),
    sharex=True,
    constrained_layout=True
)

for ax, method in zip(axes, methods):

    im = ax.imshow(
        scaled[method],
        aspect="auto",
        cmap="viridis",
        vmin=0,
        vmax=1
    )

    ax.set_title(method, fontweight="bold")
    ax.set_ylabel("Matched domain")
    ax.set_yticks(range(len(domains)))
    ax.set_yticklabels(domains)

    for boundary in [4, 8, 12, 16]:
        ax.axvline(
            boundary - 0.5,
            color="white",
            linewidth=0.8
        )

axes[-1].set_xticks(range(len(genes)))
axes[-1].set_xticklabels(
    genes, rotation=60, ha="right"
)

axes[-1].set_xlabel("Marker genes")

fig.colorbar(
    im, ax=axes,
    label="Shared gene-wise scaled mean expression",
    shrink=0.8
)

for ext in ["png", "pdf"]:
    fig.savefig(
        OUT / f"HLN_marker_comparison_heatmap.{ext}",
        dpi=300,
        bbox_inches="tight"
    )

plt.close(fig)

# Dotplot with identical color and size scales.

fig, axes = plt.subplots(
    3, 1,
    figsize=(16, 12),
    sharex=True,
    constrained_layout=True
)

for ax, method in zip(axes, methods):

    xx, yy = np.meshgrid(
        np.arange(len(genes)),
        np.arange(len(domains))
    )

    dots = ax.scatter(
        xx.ravel(),
        yy.ravel(),
        c=scaled[method].ravel(),
        s=180 * fractions[method].ravel(),
        cmap="Reds",
        vmin=0,
        vmax=1
    )

    ax.set_title(method, fontweight="bold")
    ax.set_ylabel("Matched domain")
    ax.set_yticks(range(len(domains)))
    ax.set_yticklabels(domains)
    ax.set_xlim(-0.5, len(genes)-0.5)
    ax.set_ylim(len(domains)-0.5, -0.5)

    for boundary in [4, 8, 12, 16]:
        ax.axvline(
            boundary - 0.5,
            color="lightgray",
            linewidth=0.8
        )

axes[-1].set_xticks(range(len(genes)))
axes[-1].set_xticklabels(
    genes, rotation=60, ha="right"
)

axes[-1].set_xlabel("Marker genes")

fig.colorbar(
    dots, ax=axes,
    label="Shared gene-wise scaled mean expression",
    shrink=0.8
)

handles = [
    axes[0].scatter(
        [], [], s=180*p,
        color="gray",
        label=f"{int(p*100)}%"
    )
    for p in [0.2, 0.4, 0.6, 0.8, 1.0]
]

axes[0].legend(
    handles=handles,
    title="Fraction of spots",
    loc="upper left",
    bbox_to_anchor=(1.02, 1),
    frameon=False
)

for ext in ["png", "pdf"]:
    fig.savefig(
        OUT / f"HLN_marker_comparison_dotplot.{ext}",
        dpi=300,
        bbox_inches="tight"
    )

plt.close(fig)

# Spatial domains using the same reference-matched colors.

spatial = np.asarray(adata.obsm["spatial"])
cmap = plt.get_cmap("tab10", len(domains))
domain_index = {
    d: i for i, d in enumerate(domains)
}

fig, axes = plt.subplots(
    1, 4,
    figsize=(16, 4),
    constrained_layout=True
)

for ax, method in zip(
    axes, ["Reference"] + methods
):

    labels = (
        ref if method == "Reference"
        else aligned[method]
    )

    colors = np.array([
        domain_index[x] for x in labels
    ])

    ax.scatter(
        spatial[:, 0],
        spatial[:, 1],
        c=colors,
        cmap=cmap,
        vmin=-0.5,
        vmax=len(domains)-0.5,
        s=5,
        linewidths=0
    )

    ax.set_title(method, fontweight="bold")
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.axis("off")

for ext in ["png", "pdf"]:
    fig.savefig(
        OUT / f"HLN_spatial_domain_comparison.{ext}",
        dpi=300,
        bbox_inches="tight"
    )

plt.close(fig)

protocol = {
    "dataset": "HLN",
    "seed": 2024,
    "methods": methods,
    "n_spots": int(adata.n_obs),
    "normalization": "normalize_total_10000",
    "transform": "log1p",
    "marker_groups": groups,
    "cluster_matching": "Hungarian maximum overlap with reference",
    "expression_scaling": "shared gene-wise min-max across methods",
    "purpose": "exploratory biological comparison",
    "spatialglue_metadata": sg_meta
}

with open(
    OUT / "comparison_protocol.json",
    "w", encoding="utf-8"
) as f:
    json.dump(protocol, f, indent=2)

print("\n===== CLUSTER MATCHING =====")
print(pd.DataFrame(mapping_rows).to_string(index=False))

print("\nMARKER COMPARISON COMPLETED")
print("OUTPUT:", OUT)
