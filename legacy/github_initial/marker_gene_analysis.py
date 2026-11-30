import os
import scanpy as sc
import pandas as pd
import matplotlib.pyplot as plt

adata_path = "data/HLN/adata_RNA.h5ad"
label_path = "results/HLN.txt"
save_dir = "analysis/HLN/marker_genes"

os.makedirs(save_dir, exist_ok=True)

# 读取数据
adata = sc.read_h5ad(adata_path)
adata.var_names_make_unique()

# 读取 MAGE 聚类结果
labels = pd.read_csv(label_path, header=None).iloc[:, 0].astype(str).values

# 对齐长度
n = min(adata.n_obs, len(labels))
adata = adata[:n].copy()
labels = labels[:n]

adata.obs["MAGE_cluster"] = labels

# 基础预处理
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)

# Marker gene analysis
sc.tl.rank_genes_groups(
    adata,
    groupby="MAGE_cluster",
    method="wilcoxon"
)

# 保存 marker gene 表
result = adata.uns["rank_genes_groups"]
groups = result["names"].dtype.names

marker_tables = []

for group in groups:
    df = pd.DataFrame({
        "cluster": group,
        "gene": result["names"][group],
        "score": result["scores"][group],
        "pvals": result["pvals"][group],
        "pvals_adj": result["pvals_adj"][group],
        "logfoldchanges": result["logfoldchanges"][group],
    })
    marker_tables.append(df)

marker_df = pd.concat(marker_tables, axis=0)
marker_df.to_csv(
    f"{save_dir}/HLN_marker_genes_all.csv",
    index=False
)

# Top 5 marker genes heatmap
sc.pl.rank_genes_groups_heatmap(
    adata,
    n_genes=5,
    groupby="MAGE_cluster",
    show=False,
    cmap="Reds",
    standard_scale="var"
)

plt.savefig(
    f"{save_dir}/HLN_marker_gene_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# Dotplot
sc.pl.rank_genes_groups_dotplot(
    adata,
    n_genes=5,
    groupby="MAGE_cluster",
    show=False,
    cmap="Reds"
)

plt.savefig(
    f"{save_dir}/HLN_marker_gene_dotplot.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("Saved marker gene results to:", save_dir)
print("Top marker genes:")
print(marker_df.groupby("cluster").head(5)[["cluster", "gene", "logfoldchanges", "pvals_adj"]])