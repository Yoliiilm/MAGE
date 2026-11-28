"""Revision experiments for the PeerJ review.

Hyper-parameters that the review flagged as label-tuned are chosen without
using the reference labels. The selection score is spatial purity of the
predicted partition (8-NN in tissue coordinates). Silhouette on the embedding
breaks ties. Reference ARI/NMI are recorded but never used to pick a setting.

Raw MI and any cross-metric average are not computed.
"""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
JSON_DIR = ROOT / "revision_results" / "json"
LABEL_DIR = ROOT / "revision_results" / "labels"
LOG_DIR = ROOT / "revision_results" / "logs"
SEEDS = list(range(2024, 2034))
EXPERTS = [1, 2, 3, 4, 6]
CONTRASTIVE = [0.0, 0.1, 0.5]
DIVERSITY = [0.0, 0.005, 0.05]

DATASETS = {
    "HLN": {
        "file_fold": "./Data/HLN/",
        "data_type": "10x",
        "n_clusters": 10,
        "init_k": 10,
        "RNA_weight": 5.0,
        "ADT_weight": 5.0,
        "gt_path": "./Data/HLN/GT_labels.txt",
        "reference_role": (
            "Manual spatial-domain annotation distributed with the SpatialGlue "
            "human lymph-node dataset (Long et al. 2024). The h5ad file has no obs columns; "
            "GT_labels.txt is aligned to the 3484 spots in that file."
        ),
    },
    "MB": {
        "file_fold": "./Data/Mouse_Brain/",
        "data_type": "Spatial-epigenome-transcriptome",
        "n_clusters": 14,
        "init_k": 14,
        "RNA_weight": 1.0,
        "ADT_weight": 10.0,
        "gt_path": "./Data/Mouse_Brain/MB_cluster.txt",
        "reference_role": (
            "MB_cluster.txt matches adata_RNA.obs['ATAC_clusters'] exactly "
            "(C0-C13 mapped to 0-13) on the 9196 spots kept by filter_cells(min_genes=200). "
            "Those labels are the ATAC partition from Zhang et al. 2023, not a manual anatomical annotation. "
            "RNA_clusters (11 classes in the same object) is scored separately and is not the reference file."
        ),
    },
    "SIM": {
        "file_fold": "./Data/Simulation/",
        "data_type": "Simulation",
        "n_clusters": 5,
        "init_k": 5,
        "RNA_weight": 1.0,
        "ADT_weight": 5.0,
        "gt_path": "./Data/Simulation/GT.txt",
        "reference_role": (
            "Synthetic five-class labels shipped with the SpatialGlue simulation (GT.txt)."
        ),
    },
}


def _fmt(value):
    return f"{float(value):.3f}"


# Reuse the project data without copying large input files.
for _spec in DATASETS.values():
    _spec['file_fold'] = str(ROOT.parents[1] / _spec['file_fold']).replace('\\', '/')
    if not _spec['file_fold'].endswith('/'):
        _spec['file_fold'] += '/'
    _spec['gt_path'] = str(ROOT.parents[1] / _spec['gt_path'])


def tag(job):
    return (
        f"{job['dataset']}_{job['family']}_{job['encoder']}_{job['fusion']}"
        f"_E{int(job['num_experts'])}_c{_fmt(job['contrastive_weight'])}"
        f"_d{_fmt(job['diversity_weight'])}_s{int(job['seed'])}"
    )


def json_path(job):
    return JSON_DIR / f"{tag(job)}.json"


def load_records():
    records = []
    if not JSON_DIR.exists():
        return records
    for path in sorted(JSON_DIR.glob("*.json")):
        try:
            record = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        if "ari" in record:
            record["_path"] = str(path)
            records.append(record)
    return records


def _same(record, job, keys):
    for key in keys:
        left = record.get(key)
        right = job.get(key)
        if isinstance(right, float) or isinstance(left, float):
            if left is None or not math.isclose(float(left), float(right), rel_tol=0, abs_tol=1e-8):
                return False
        elif left != right:
            return False
    return True


def already_done(job, need_analysis=False):
    path = json_path(job)
    if not path.exists():
        return False
    try:
        record = json.loads(path.read_text())
    except json.JSONDecodeError:
        return False
    if "ari" not in record:
        return False
    if need_analysis and "analysis" not in record and "analysis_error" not in record:
        return False
    return True


def run_job(job, need_analysis=False):
    path = json_path(job)
    path.parent.mkdir(parents=True, exist_ok=True)
    if already_done(job, need_analysis=need_analysis):
        print(f"SKIP {tag(job)}", flush=True)
        return
    spec = DATASETS[job["dataset"]]
    label_path = LABEL_DIR / f"{tag(job)}.txt"
    vis_path = LABEL_DIR / f"{tag(job)}.png"
    label_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{tag(job)}.log"
    script = "main.py" if job["family"] == "praga" else "main_expert_enhanced.py"
    cmd = [
        sys.executable, script,
        "--file_fold", spec["file_fold"],
        "--data_type", spec["data_type"],
        "--n_clusters", str(spec["n_clusters"]),
        "--init_k", str(spec["init_k"]),
        "--KNN_k", "20",
        "--alpha", "0.9",
        "--cl_weight", "1.0",
        "--RNA_weight", str(spec["RNA_weight"]),
        "--ADT_weight", str(spec["ADT_weight"]),
        "--tau", "2.0",
        "--seed", str(job["seed"]),
        "--encoder", job["encoder"],
        "--fusion", job["fusion"],
        "--family", "mage" if job["family"] == "mage" else "praga",
        "--num_experts", str(job["num_experts"]),
        "--diversity_weight", str(job["diversity_weight"]),
        "--contrastive_weight", str(job["contrastive_weight"]),
        "--temperature_lr_factor", "0.2",
        "--patience", "0",
        "--skip_vis",
        "--txt_out_path", str(label_path),
        "--vis_out_path", str(vis_path),
        "--metrics_json", str(path),
        "--gt_path", spec["gt_path"],
        "--dataset_name", job["dataset"],
        "--reference_role", spec["reference_role"],
    ]
    if job.get("analyze"):
        cmd.append("--analyze")
    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "MPLBACKEND": "Agg",
        "PYTHONUNBUFFERED": "1",
    })
    prefix = env.get("CONDA_PREFIX", "")
    if prefix and os.name != 'nt':
        env["R_HOME"] = str(Path(prefix) / "lib" / "R")
    print(f"RUN {tag(job)}", flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        completed = subprocess.run(cmd, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
    if completed.returncode != 0 or not path.exists():
        print(f"FAIL {tag(job)} exit={completed.returncode} log={log_path}", flush=True)
    else:
        print(f"OK {tag(job)}", flush=True)


def base_job(**kwargs):
    job = {
        "family": "mage",
        "encoder": "gat",
        "fusion": "moe",
        "num_experts": 3,
        "contrastive_weight": 0.1,
        "diversity_weight": 0.005,
        "seed": 2024,
        "analyze": False,
    }
    job.update(kwargs)
    return job


def pick_best(records, **filters):
    rows = []
    for record in records:
        ok = True
        for key, value in filters.items():
            left = record.get(key)
            if isinstance(value, float):
                ok = left is not None and math.isclose(float(left), value, rel_tol=0, abs_tol=1e-8)
            elif isinstance(value, (list, tuple)):
                ok = left in value
            else:
                ok = left == value
            if not ok:
                break
        if ok and record.get("seed") == 2024:
            rows.append(record)
    if not rows:
        return None
    rows.sort(key=lambda r: (
        -float(r.get("spatial_purity", -1)),
        -float(r.get("silhouette_pred", -9)),
        int(r.get("num_experts") or 0),
        float(r.get("contrastive_weight") or 0),
        float(r.get("diversity_weight") or 0),
    ))
    return rows[0]


def write_provenance():
    out = ROOT / "revision_results" / "label_provenance.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "HLN": DATASETS["HLN"]["reference_role"],
        "MB": DATASETS["MB"]["reference_role"],
        "SIM": DATASETS["SIM"]["reference_role"],
        "selection_rule": (
            "Choose contrastive_weight and diversity_weight on HLN only, at E=3, GAT, MoE, seed 2024, "
            "by maximum spatial purity. Break ties by embedding silhouette, then by the smaller weight. "
            "Freeze that pair for every dataset. Then, on each dataset, choose E from {1,2,3,4,6} "
            "by the same label-free rule. Reference ARI, NMI, AMI, F1 and Jaccard are not inputs to selection."
        ),
        "not_reported": "Raw mutual information and any average that mixes it with bounded metrics.",
        "seed_list": SEEDS,
        "patience": 0,
        "hardware": "Single NVIDIA GPU visible as cuda:0. Peak memory is torch.cuda.max_memory_allocated.",
    }
    out.write_text(json.dumps(payload, indent=2))
    (ROOT / "revision_results" / "PROTOCOL.txt").write_text(
        payload["selection_rule"] + "\n\nMB reference:\n" + payload["MB"] + "\n\nHLN reference:\n" + payload["HLN"] + "\n"
    )


def run_grids():
    for contrastive in CONTRASTIVE:
        for diversity in DIVERSITY:
            run_job(base_job(
                dataset="HLN", num_experts=3,
                contrastive_weight=contrastive, diversity_weight=diversity,
            ))
    records = load_records()
    chosen = pick_best(
        records, dataset="HLN", family="mage", encoder="gat", fusion="moe", num_experts=3,
    )
    if chosen is None:
        contrastive, diversity = 0.1, 0.005
    else:
        contrastive = float(chosen["contrastive_weight"])
        diversity = float(chosen["diversity_weight"])
    for dataset in DATASETS:
        for experts in EXPERTS:
            run_job(base_job(
                dataset=dataset, num_experts=experts,
                contrastive_weight=contrastive, diversity_weight=diversity,
            ))
    return contrastive, diversity


def selected_experts(contrastive, diversity):
    records = load_records()
    chosen = {}
    for dataset in DATASETS:
        best = pick_best(
            records, dataset=dataset, family="mage", encoder="gat", fusion="moe",
            contrastive_weight=contrastive, diversity_weight=diversity,
        )
        # pick_best does not filter E. Restrict to the grid.
        rows = [
            r for r in records
            if r.get("dataset") == dataset and r.get("family") == "mage"
            and r.get("encoder") == "gat" and r.get("fusion") == "moe"
            and r.get("seed") == 2024 and int(r.get("num_experts") or -1) in EXPERTS
            and math.isclose(float(r.get("contrastive_weight", -1)), contrastive, abs_tol=1e-8)
            and math.isclose(float(r.get("diversity_weight", -1)), diversity, abs_tol=1e-8)
        ]
        if not rows:
            chosen[dataset] = 3
            continue
        rows.sort(key=lambda r: (
            -float(r.get("spatial_purity", -1)),
            -float(r.get("silhouette_pred", -9)),
            int(r["num_experts"]),
        ))
        chosen[dataset] = int(rows[0]["num_experts"])
    path = ROOT / "revision_results" / "selection.json"
    path.write_text(json.dumps({
        "contrastive_weight": contrastive,
        "diversity_weight": diversity,
        "num_experts": chosen,
        "rule": "spatial_purity, then silhouette_pred, then smaller E",
    }, indent=2))
    print("SELECTION", path.read_text(), flush=True)
    return chosen


def run_eval(contrastive, diversity, experts_by_dataset):
    for dataset, experts in experts_by_dataset.items():
        variants = [
            base_job(dataset=dataset, num_experts=experts, contrastive_weight=contrastive,
                     diversity_weight=diversity, encoder="gat", fusion="moe", family="mage"),
            base_job(dataset=dataset, num_experts=1, contrastive_weight=contrastive,
                     diversity_weight=diversity, encoder="gat", fusion="mlp", family="mage"),
            base_job(dataset=dataset, num_experts=experts, contrastive_weight=contrastive,
                     diversity_weight=diversity, encoder="gcn", fusion="moe", family="mage"),
            base_job(dataset=dataset, num_experts=experts, contrastive_weight=contrastive,
                     diversity_weight=diversity, encoder="gat", fusion="matched", family="mage"),
            base_job(dataset=dataset, num_experts=0, contrastive_weight=0.0,
                     diversity_weight=0.0, encoder="gcn", fusion="mlp", family="praga"),
        ]
        for seed in SEEDS:
            for variant in variants:
                job = dict(variant)
                job["seed"] = seed
                job["analyze"] = bool(seed == 2024 and job["family"] == "mage" and job["fusion"] == "moe" and job["encoder"] == "gat")
                run_job(job, need_analysis=job["analyze"])


def _mean_sd(values):
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return None, None
    if len(arr) == 1:
        return float(arr[0]), 0.0
    return float(arr.mean()), float(arr.std(ddof=1))


def summarize():
    records = load_records()
    if not records:
        print("No records to summarize", flush=True)
        return
    table = ROOT / "revision_results" / "metrics_long.csv"
    keys = [
        "dataset", "family", "encoder", "fusion", "num_experts", "contrastive_weight",
        "diversity_weight", "seed", "n_cells", "stopped_epoch", "epochs_max", "train_seconds",
        "peak_gpu_mb", "fusion_params", "total_params", "optimizer", "learning_rate",
        "ari", "nmi", "ami", "fmi", "v_measure", "homogeneity", "completeness", "jaccard", "f1",
        "spatial_purity", "silhouette_pred", "silhouette_ref", "calinski_harabasz_pred",
        "davies_bouldin_pred", "ari_rna_clusters", "nmi_rna_clusters", "ari_atac_clusters",
        "nmi_atac_clusters",
    ]
    with table.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            writer.writerow(record)

    groups = {}
    for record in records:
        key = (
            record["dataset"], record["family"], record["encoder"], record["fusion"],
            int(record["num_experts"]), _fmt(record["contrastive_weight"]), _fmt(record["diversity_weight"]),
        )
        groups.setdefault(key, []).append(record)
    summary_path = ROOT / "revision_results" / "summary_mean_sd.csv"
    metrics = ["ari", "nmi", "ami", "spatial_purity", "silhouette_pred", "train_seconds", "peak_gpu_mb"]
    with summary_path.open("w", newline="") as handle:
        header = ["dataset", "family", "encoder", "fusion", "num_experts", "contrastive_weight",
                  "diversity_weight", "n_seeds", "n_finite", "n_diverged"]
        for metric in metrics:
            header += [f"{metric}_mean", f"{metric}_sd"]
        writer = csv.writer(handle)
        writer.writerow(header)
        for key, rows in sorted(groups.items()):
            line = list(key) + [
                len(rows),
                sum(r.get("ari") is not None for r in rows),
                sum(r.get("status") == "diverged" for r in rows),
            ]
            for metric in metrics:
                mean, sd = _mean_sd([r[metric] for r in rows if r.get(metric) is not None])
                line += [mean, sd]
            writer.writerow(line)

    _wilcoxon(records)
    _class_table(records)
    print(f"WROTE {table} and {summary_path}", flush=True)


def _wilcoxon(records):
    from scipy.stats import wilcoxon
    selection_path = ROOT / "revision_results" / "selection.json"
    if not selection_path.exists():
        return
    selection = json.loads(selection_path.read_text())
    out = []
    for dataset, experts in selection["num_experts"].items():
        def rows(family, encoder, fusion, n_exp, c, d):
            found = {}
            for record in records:
                if record.get("dataset") != dataset or record.get("family") != family:
                    continue
                if record.get("encoder") != encoder or record.get("fusion") != fusion:
                    continue
                if int(record.get("num_experts") or 0) != int(n_exp):
                    continue
                if not math.isclose(float(record.get("contrastive_weight", -1)), float(c), abs_tol=1e-8):
                    continue
                if not math.isclose(float(record.get("diversity_weight", -1)), float(d), abs_tol=1e-8):
                    continue
                found[int(record["seed"])] = record
            return found

        mage = rows("mage", "gat", "moe", experts, selection["contrastive_weight"], selection["diversity_weight"])
        comparators = {
            "praga": rows("praga", "gcn", "mlp", 0, 0.0, 0.0),
            "no_moe": rows("mage", "gat", "mlp", 1, selection["contrastive_weight"], selection["diversity_weight"]),
            "gcn": rows("mage", "gcn", "moe", experts, selection["contrastive_weight"], selection["diversity_weight"]),
            "matched_mlp": rows("mage", "gat", "matched", experts, selection["contrastive_weight"], selection["diversity_weight"]),
        }
        for name, other in comparators.items():
            shared = sorted(set(mage) & set(other))
            for metric in ("ari", "nmi", "spatial_purity"):
                diff = [mage[s][metric] - other[s][metric] for s in shared if mage[s].get(metric) is not None and other[s].get(metric) is not None]
                entry = {
                    "dataset": dataset,
                    "comparison": f"mage_minus_{name}",
                    "metric": metric,
                    "n": len(diff),
                    "mean_diff": float(np.mean(diff)) if diff else None,
                }
                if len(diff) >= 6 and np.any(np.abs(diff) > 1e-12):
                    stat = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
                    entry["wilcoxon_stat"] = float(stat.statistic)
                    entry["p_value"] = float(stat.pvalue)
                else:
                    entry["wilcoxon_stat"] = None
                    entry["p_value"] = None
                out.append(entry)
    path = ROOT / "revision_results" / "paired_tests.json"
    path.write_text(json.dumps(out, indent=2))


def _class_table(records):
    rows = []
    for record in records:
        if record.get("seed") != 2024 or "per_class" not in record:
            continue
        for item in record["per_class"]:
            rows.append({
                "dataset": record["dataset"],
                "family": record["family"],
                "encoder": record["encoder"],
                "fusion": record["fusion"],
                "num_experts": record["num_experts"],
                **item,
            })
    if not rows:
        return
    path = ROOT / "revision_results" / "per_class_recall.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["all", "grid", "eval", "summarize"], default="all")
    args = parser.parse_args()
    for folder in (JSON_DIR, LABEL_DIR, LOG_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    write_provenance()
    if args.phase == "summarize":
        summarize()
        return
    contrastive, diversity = (0.1, 0.005)
    if args.phase in ("all", "grid"):
        contrastive, diversity = run_grids()
    else:
        selection_path = ROOT / "revision_results" / "selection.json"
        if selection_path.exists():
            saved = json.loads(selection_path.read_text())
            contrastive = float(saved["contrastive_weight"])
            diversity = float(saved["diversity_weight"])
    if args.phase == 'eval':
        # Fixed reproduction of the supplied revision selection, no reselection.
        contrastive, diversity = 0.5, 0.0
        experts = {'HLN': 3, 'MB': 2, 'SIM': 1}
    else:
        experts = selected_experts(contrastive, diversity)
    if args.phase in ("all", "eval"):
        run_eval(contrastive, diversity, experts)
    summarize()


if __name__ == "__main__":
    main()
