# MAGE: Expert-Guided Attention for Spatial Multi-modal Omics

MAGE integrates spatial multi-modal omics measurements using expert-guided attention. This repository provides the implementation, fixed experiment launcher, experiment records, manuscript and complete manuscript figure collection. Historical implementations are retained under `legacy/`.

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
| `figures/` | Complete manuscript image collection, indexed by manuscript figure number |
| `paper/` | Manuscript PDF, LaTeX source, bibliography and document class |
| `legacy/` | Historical GitHub/local implementations |
| `MANIFEST.csv` | File sizes and SHA-256 checksums |

Compile `paper/main.tex` with XeLaTeX and BibTeX, or Tectonic, from the `paper/` directory. The source loads all manuscript images from `figures/`; [the figure index](figures/README.md) lists every image, including multi-panel components. Additional statistical panels and their data are in `figures/analysis/`. The manuscript PDF is available at [paper/main.pdf](paper/main.pdf).

Fusion comparisons retain dataset-specific Holm families and the recorded valid-run counts. Historical GCN/PRAGA records retain their original scope. Perturbation and marker analyses are interpreted within their recorded evaluation settings. The supplied metadata retain scientific provenance; absolute paths in archived records are historical rather than portable launch instructions.

## License and repository access

The existing AGPL-3.0 license is retained. PRAGA-derived and vendored third-party components retain their attribution and licenses. Raw matrices, environments, compiler files, temporary previews and email exports are excluded.

Repository: https://github.com/Yoliiilm/MAGE. Use the Git commit identifier when citing a specific version.
