# MAGE: Expert-Guided Attention for Spatial Multi-modal Omics

This repository contains the original implementation and the **attention-repaired v1** PeerJ revision, organized on 29 November 2026. The repaired results and corresponding paper are the current review candidate. Original and exploratory results must not be mixed.

## Start here

| Location | Purpose |
|---|---|
| `run_reproduction.py` | Portable fixed-protocol launcher; default = repaired main models |
| `peerj_exact_reproduction/attention_repair_v1/source/` | Exact archived repaired model/trainer source |
| `peerj_exact_reproduction/attention_repair_v1/results/` | Main-model records, sensitivity/pilot records, labels, embeddings and interpretation exports; select by full job tag |
| `peerj_exact_reproduction/attention_repair_v1/final_controls_v1/` | Repaired fusion controls and additional sensitivity records |
| `MAGE_fig1_fig14_updated/` | Statistical figure data and panels; read its detailed display/aggregation protocol |
| `peerj_revision_writing/peerj_source_20261129/` | Final LaTeX review candidate, 18 linked figures, compiled PDF and 20-point reply |
| `peerj_exact_reproduction/revision_source/` | Earlier formal baseline records and original revision source; reused GCN/PRAGA records are identified in the paper |
| `peerj_exact_reproduction/recent_baselines/` | MISO shared-feature baseline, actual package versions, vendor commit/license and 30-run records |
| `peerj_exact_reproduction/data_provenance/` | Public-input byte-level audit and export/audit scripts |
| `legacy/github_initial/` | Previous GitHub root, preserved as historical material |
| `legacy/local_original/` | Original local MAGE code, not the repaired-v1 default |

The paper directory contains newer repaired spatial/UMAP panels and a more saturated Figure 18 than the historical statistical figure folder. Use the images referenced by `main.tex` for submission. Do not substitute older images merely because their filenames look similar.

## Environment

Recorded environment: Python 3.8.20, PyTorch 2.4.0+cu118, NumPy 1.22.3, Scanpy 1.9.1, scikit-learn 1.1.1 and rpy2 3.4.1. See `requirements-reproduction.txt` and `peerj_exact_reproduction/recent_baselines/environment.json` for the recorded package versions. These are a recorded package set, not a complete OS/CUDA/R lockfile. R plus the `mclust` package must be installed and discoverable by rpy2. On Windows set `R_HOME` to your own R installation; do not copy a different user's installation path.

For an existing compatible Python 3.8 environment:

```powershell
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu118 -r requirements-reproduction.txt
```

Upstream PRAGA-derived components and the vendored MISO code retain their attribution and licenses. The MAGE code uses the existing AGPL-3.0 license; third-party code retains its own license. Historical dependency files remain under `legacy/`.

## Input data

Download the public benchmark archive from [Zenodo record 14591305](https://zenodo.org/records/14591305) and extract it into this layout. Raw matrices and duplicate data archives are deliberately not stored in Git:

```text
Data/
  HLN/          adata_RNA.h5ad, adata_ADT.h5ad, GT_labels.txt
  Mouse_Brain/  adata_RNA.h5ad, adata_peaks_normalized.h5ad, MB_cluster.txt
  Simulation/   adata_RNA.h5ad, adata_ADT.h5ad, adata_ATAC.h5ad, GT.txt
```

Small supplied reference-label files are included. `public_input_audit.json` records checksums for seven AnnData matrices against the public archive. The MB reference is an ATAC-derived computational partition, not independent anatomical ground truth. Original-count provenance must not be inferred solely from integer-valued entries.

## Fixed reproduction

No training is started by cloning the repository. Preview the default 30 main-model jobs without training dependencies:

```powershell
python run_reproduction.py --phase main --dry-run
```

Run repaired main models, fusion controls, descriptive single-seed sensitivity or unchanged-path baselines explicitly:

```powershell
python -u run_reproduction.py --phase main --analyze
python -u run_reproduction.py --phase controls
python -u run_reproduction.py --phase sensitivity
python -u run_reproduction.py --phase baselines
```

For one smoke run: `python -u run_reproduction.py --phase main --dataset HLN --seeds 2024`. Use `--data-root` and `--output` to select other directories. Completed jobs in the selected output directory are skipped by the archived runner. Do not reuse an output directory from a different code/configuration version. `all` means main+fusion controls; sensitivity and baselines remain separate phases.

| Dataset | Experts | Main training epochs | Seeds |
|---|---:|---:|---|
| HLN | 3 | 30 | 2024–2033 |
| MB | 2 | 300 | 2024–2033 |
| Synthetic (SIM) | 1 | 200 | 2024–2033 |

Main and fusion-control settings retain contrastive weight 0.5, diversity weight 0, patience 0. Single MLP uses the same repaired encoder with fusion replaced; matched MLP is a separate capacity control. The launcher does not run label-based parameter selection. The archived `revision_run.py --phase all` includes historical selection logic; it is not the recommended final-revision entry point.

The attention repair uses positive mixed support on nonempty rows, positive original spatial support for empty rows and self-only support for spatial isolates. Chunk evaluation checks for effective edges rather than a signed sum. See `PROTOCOL.json` and `test_repair.py`.

## Results and limitations

Main-model means are reported in `main_mean_sd.csv`. Figure-level data, fusion-only adjusted tests and encoder comparisons are supplied separately. Fusion tests use six-test Holm families per dataset; the separate encoder question uses two-test families. Do not pool sensitivity records or pilots into the ten-seed formal means. Archived JSON files may contain original absolute paths and historical nonfinite diagnostic fields; these are provenance, not portable paths or missing values to impute.

PRAGA retains 9/7/10 valid runs for HLN/MB/SIM; four failures are disclosed. MISO uses shared PCA/LSI features with official sparse 100-neighbor affinity and native KMeans, not an exact native-input/environment reproduction. MoE does not uniformly outperform Single MLP. Marker analysis is exploratory and latent modality masking is not causal evidence. Single-expert SIM does not demonstrate multi-expert specialization. Read the paper and figure protocols for the full scope.

## Paper and figures

- Compile `peerj_revision_writing/peerj_source_20261129/main.tex` with XeLaTeX + BibTeX, or Tectonic.
- The accompanying `main.pdf` has 41 pages, line numbers and 18 figures.
- `response_letter.pdf` addresses twenty reviewer points. It is an author-review candidate, not a record of resubmission or acceptance.
- `make_repaired_spatial_panels.py` rebuilds the three repaired seed-2024 spatial/UMAP panels from saved embeddings/labels; no training or favorable-seed selection is needed.
- `REPOSITORY_MANIFEST.csv` maps selected uploads to local source files and records original/uploaded hashes. Text normalization and removed private notification URLs are identified.

Large raw inputs, repeated ZIPs, local environments, compiler binaries, temporary renders, email exports and exploratory-v2 drafts are excluded. Original local files remain untouched. The repository remains private; access for reviewers must be arranged separately before citing it as publicly available code.
