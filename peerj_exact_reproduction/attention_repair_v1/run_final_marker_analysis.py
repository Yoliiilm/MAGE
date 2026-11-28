from pathlib import Path
import json
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from scipy import sparse

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]

OUT = ROOT / "final_audit" / "marker_genes_v2"
OUT.mkdir(parents=True, exist_ok=True)

TAG = "HLN_mage_gat_moe_E3_c0.500_d0.000_s2024"

RNA = PROJECT / "Data" / "HLN" / "adata_RNA.h5ad"
NPZ = ROOT / "results" / "embeddings" / (TAG + ".npz")
LABEL = ROOT / "results" / "labels" / (TAG + ".txt")

print("Loading HLN RNA expression...", flush=True)

adata = sc.read_h5ad(RNA)

with np.load(NPZ, allow_pickle=False) as saved:
    ids = saved["spot_ids"].astype(str)

pred = np.loadtxt(
    LABEL, dtype=int
).reshape(-1)

assert adata.obs_names.is_unique
assert len(np.unique(ids)) == len(ids)
assert len(pred) == len(ids)
assert set(adata.obs_names) == set(ids)

adata = adata[ids].copy()

assert np.array_equal(
    adata.obs_names.astype(str), ids
)

adata.var["original_gene_name"] = (
    adata.var_names.astype(str)
)

adata.var_names_make_unique()

assert adata.var_names.is_unique

gene_mapping = pd.DataFrame({
    "unique_gene_name": adata.var_names.astype(str),
    "original_gene_name":
        adata.var["original_gene_name"].astype(str).to_numpy()
})

gene_mapping.to_csv(
    OUT / "gene_name_mapping.csv",
    index=False,
    encoding="utf-8-sig"
)

adata.obs["MAGE_cluster"] = pd.Categorical(
    pred.astype(str),
    categories=[
        str(x) for x in sorted(np.unique(pred))
    ]
)

pd.DataFrame({
    "spot_id": ids,
    "cluster": pred
}).to_csv(
    OUT / "aligned_prediction_labels.csv",
    index=False,
    encoding="utf-8-sig"
)

print("Checking count matrix...", flush=True)

x = (
    adata.X.data if sparse.issparse(adata.X)
    else np.asarray(adata.X).ravel()
)

assert np.isfinite(x).all()
assert np.min(x) >= 0
assert np.allclose(x, np.rint(x))
assert adata.uns.get("log1p") is None

print("Normalizing expression...", flush=True)

sc.pp.filter_genes(
    adata, min_cells=3
)

sc.pp.normalize_total(
    adata, target_sum=10000
)

sc.pp.log1p(adata)

print("Running Wilcoxon differential expression...", flush=True)

sc.tl.rank_genes_groups(
    adata,
    groupby="MAGE_cluster",
    reference="rest",
    method="wilcoxon",
    corr_method="benjamini-hochberg",
    use_raw=False,
    pts=True,
    tie_correct=True,
    n_genes=adata.n_vars
)

all_markers = sc.get.rank_genes_groups_df(
    adata, group=None
)

name_map = adata.var[
    "original_gene_name"
].to_dict()

all_markers["original_gene_name"] = (
    all_markers["names"].map(name_map)
)

all_markers.to_csv(
    OUT / "HLN_marker_genes_all.csv",
    index=False,
    encoding="utf-8-sig"
)

significant = all_markers.loc[
    (all_markers["pvals_adj"] < 0.05) &
    (all_markers["logfoldchanges"] > 0.5)
].copy()

significant.to_csv(
    OUT / "HLN_significant_markers.csv",
    index=False,
    encoding="utf-8-sig"
)

top = (
    significant
    .sort_values(
        ["group", "scores"],
        ascending=[True, False]
    )
    .groupby("group", observed=True)
    .head(5)
)

top.to_csv(
    OUT / "HLN_top5_markers.csv",
    index=False,
    encoding="utf-8-sig"
)

summary = significant.groupby(
    "group", observed=True
).size().rename(
    "significant_markers"
).reset_index()

summary.to_csv(
    OUT / "marker_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

genes = list(dict.fromkeys(
    top["names"].tolist()
))

if not genes:
    raise RuntimeError(
        "No markers passed the specified thresholds."
    )

print("Generating dotplot...", flush=True)

sc.pl.dotplot(
    adata,
    var_names=genes,
    groupby="MAGE_cluster",
    standard_scale="var",
    cmap="Reds",
    show=False
)

plt.savefig(
    OUT / "HLN_marker_dotplot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.savefig(
    OUT / "HLN_marker_dotplot.pdf",
    bbox_inches="tight"
)

plt.close("all")

print("Generating heatmap...", flush=True)

sc.pl.matrixplot(
    adata,
    var_names=genes,
    groupby="MAGE_cluster",
    standard_scale="var",
    cmap="viridis",
    show=False
)

plt.savefig(
    OUT / "HLN_marker_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.savefig(
    OUT / "HLN_marker_heatmap.pdf",
    bbox_inches="tight"
)

plt.close("all")

metadata = {
    "dataset": "HLN",
    "experiment": TAG,
    "seed": 2024,
    "model_revision": "attention_repair_v1",
    "n_spots": int(adata.n_obs),
    "n_genes_after_filter": int(adata.n_vars),
    "n_clusters": int(len(np.unique(pred))),
    "normalization_target": 10000,
    "log_transform": "log1p",
    "minimum_cells_per_gene": 3,
    "test": "Wilcoxon",
    "tie_correct": True,
    "correction": "Benjamini-Hochberg",
    "adjusted_p_threshold": 0.05,
    "log2_fold_change_threshold": 0.5,
    "reference": "rest",
    "top_markers_per_cluster": 5,
    "alignment_verified": True,
    "significant_marker_records": int(len(significant)),
    "scanpy_version": sc.__version__
}

with open(
    OUT / "marker_analysis_protocol.json",
    "w", encoding="utf-8"
) as f:
    json.dump(metadata, f, indent=2)

print("\n===== MARKER GENE SUMMARY =====")
print(summary.to_string(index=False))

print("\n===== TOP MARKERS =====")
print(top[[
    "group", "names", "original_gene_name",
    "logfoldchanges", "pvals_adj"
]].to_string(index=False))

print("\nMARKER ANALYSIS COMPLETED")
print("OUTPUT:", OUT)
