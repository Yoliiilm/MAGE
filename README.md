# MAGE: Expert-Guided Attention for Spatial Multi-modal Omics

This package contains the attention-repaired v1 implementation, fixed experiment launcher, archived experiment records and the local single-article manuscript selected on 29 November 2026. Historical implementations are kept under `legacy/`. The paper source and its existing compiled PDF are preserved without changing scientific content.

## Reproduce the fixed experiments

Use the recorded Python 3.8.20 environment. `requirements-reproduction.txt` records Python packages; R with `mclust`, compatible CUDA and system libraries are also required. The recorded packages are not a complete environment lockfile.

```bash
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu118 -r requirements-reproduction.txt
python run_reproduction.py --phase main --dry-run
python -u run_reproduction.py --phase main --analyze
python -u run_reproduction.py --phase controls
python -u run_reproduction.py --phase sensitivity
python -u run_reproduction.py --phase baselines
```

`--dry-run` prints jobs without training or importing training dependencies. For a single run use `--dataset HLN --seeds 2024`. `--data-root` and `--output` select input and new output locations. The default main-model protocol uses HLN/MB/SIM expert counts 3/2/1 and seeds 2024–2033. Sensitivity and historical baselines are separate phases. Existing archived results are preserved; use a fresh output directory for a new protocol.

## Input data

Benchmark source: https://zenodo.org/records/14591305. Download the AnnData matrices separately and extract them as follows. Small reference-label files are included. Input provenance and checksum records are in `peerj_exact_reproduction/data_provenance/`.

```text
Data/
  HLN/         adata_RNA.h5ad, adata_ADT.h5ad, GT_labels.txt
  Mouse_Brain/ adata_RNA.h5ad, adata_peaks_normalized.h5ad, MB_cluster.txt
  Simulation/  adata_RNA.h5ad, adata_ADT.h5ad, adata_ATAC.h5ad, GT.txt
```

The MB reference is an ATAC-derived computational partition. RNA/ADT are used for HLN; RNA/ATAC for MB; RNA/ADT/ATAC for SIM. The MISO evaluation uses shared preprocessed features and its recorded native clustering settings; its source, license and environment records are retained under `recent_baselines/`.

## Directory guide

| Path | Contents |
|---|---|
| `run_reproduction.py` | Fixed-protocol launcher |
| `peerj_exact_reproduction/attention_repair_v1/source/` | Repaired source, including the complete `PRAGA/` package |
| `peerj_exact_reproduction/attention_repair_v1/PROTOCOL.json` | Recorded repair and experiment settings |
| `peerj_exact_reproduction/attention_repair_v1/results/` | Per-run main-model outputs; use full job tags to distinguish formal runs and diagnostics |
| `peerj_exact_reproduction/attention_repair_v1/final_controls_v1/` | Fusion controls and their records |
| `peerj_exact_reproduction/attention_repair_v1/final_audit/` | Recomputed summaries and interpretation records |
| `peerj_exact_reproduction/revision_source/` | Earlier source and baseline records, with their historical scope |
| `peerj_exact_reproduction/recent_baselines/` | MISO implementation, environment, license and run records |
| `MAGE_fig1_fig14_updated/` | Statistical figure scripts, panel data and aggregation protocol |
| `paper/current_20261129/` | Selected 20-page single-article PDF, LaTeX source, bibliography, class and figures |
| `legacy/` | Historical GitHub/local implementations |
| `UPLOAD_MANIFEST.csv` | Source mapping, byte sizes and SHA-256 checksums |

Compile `paper/current_20261129/main.tex` with XeLaTeX and BibTeX, or Tectonic. Use its actual image references: older statistical filenames do not represent current paper figure numbers. Older 41-page manuscript copies and reviewer correspondence are excluded from this package. The existing response letter requires its locations to be checked against the selected 20-page manuscript before journal submission.

Fusion comparisons retain dataset-specific Holm families and the recorded valid-run counts. Historical GCN/PRAGA records retain their original scope. Perturbation and marker analyses are interpreted within their recorded evaluation settings. The supplied metadata retain scientific provenance; absolute paths in archived records are historical rather than portable launch instructions.

## License and repository access

The existing AGPL-3.0 license is retained. PRAGA-derived and vendored third-party components retain their attribution and licenses. Raw matrices, environments, compiler files, temporary previews and email exports are excluded.

Target repository: https://github.com/Yoliiilm/MAGE. The repository is public, verified on 30 November 2026. This update provides the organized source, archived records and selected manuscript. Use the Git commit identifier when citing a specific version.
