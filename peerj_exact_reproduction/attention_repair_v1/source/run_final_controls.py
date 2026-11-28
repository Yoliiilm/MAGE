import math
import json
from pathlib import Path
import revision_run as r

ROOT = Path.cwd().parent

# DATA_PATH_FIX_BEGIN
import os

PROJECT = ROOT.parents[1]

for key in list(os.environ):
    if key.startswith("MAGE_DIAGNOSTIC_"):
        os.environ.pop(key)

os.environ.pop("MAGE_INTERPRET_EXPORT", None)

datasets = [
    ("HLN", "HLN", "GT_labels.txt",
     ["adata_RNA.h5ad", "adata_ADT.h5ad"]),
    ("MB", "Mouse_Brain", "MB_cluster.txt",
     ["adata_RNA.h5ad", "adata_peaks_normalized.h5ad"]),
    ("SIM", "Simulation", "GT.txt",
     ["adata_RNA.h5ad", "adata_ADT.h5ad", "adata_ATAC.h5ad"])
]

for ds, folder, gt, files in datasets:
    directory = PROJECT / "Data" / folder
    r.DATASETS[ds]["file_fold"] = directory.as_posix() + "/"
    r.DATASETS[ds]["gt_path"] = str(directory / gt)

    for name in files + [gt]:
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(str(path))
        print("DATA OK:", path, flush=True)

print("ALL DATA PATHS VERIFIED", flush=True)
# DATA_PATH_FIX_END

EXISTING = ROOT / "results" / "json"
OUT = ROOT / "final_controls_v1"

r.JSON_DIR = OUT / "json"
r.LABEL_DIR = OUT / "labels"
r.LOG_DIR = OUT / "logs"

jobs = []

# 1. Attention-repaired ablation controls
for dataset, experts in [
    ("HLN", 3),
    ("MB", 2),
    ("SIM", 1)
]:
    for fusion, e in [
        ("mlp", 1),
        ("matched", experts)
    ]:
        for seed in range(2024, 2034):
            jobs.append(r.base_job(
                dataset=dataset,
                family="mage",
                encoder="gat",
                fusion=fusion,
                num_experts=e,
                contrastive_weight=0.5,
                diversity_weight=0.0,
                seed=seed,
                analyze=False
            ))

# 2. Missing MB expert sensitivity runs
for e in [1, 2, 3, 4, 6]:
    jobs.append(r.base_job(
        dataset="MB",
        family="mage",
        encoder="gat",
        fusion="moe",
        num_experts=e,
        contrastive_weight=0.5,
        diversity_weight=0.0,
        seed=2024,
        analyze=False
    ))

def valid(path):
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        return all(
            math.isfinite(float(record[k]))
            for k in ["ari", "nmi"]
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False

pending = []

for job in jobs:
    name = r.tag(job) + ".json"

    if valid(EXISTING / name) or valid(r.JSON_DIR / name):
        print("EXISTING:", name, flush=True)
    else:
        pending.append(job)

print("\nTOTAL:", len(jobs), flush=True)
print("EXISTING:", len(jobs) - len(pending), flush=True)
print("PENDING:", len(pending), flush=True)

failed = []

for i, job in enumerate(pending, 1):
    print(
        f"\n[{i}/{len(pending)}] {r.tag(job)}",
        flush=True
    )

    r.run_job(job)

    if not valid(r.JSON_DIR / (r.tag(job) + ".json")):
        failed.append(r.tag(job))
        raise RuntimeError(
            "Experiment failed. Inspect the log before resuming: "
            + r.tag(job)
        )

OUT.mkdir(parents=True, exist_ok=True)

summary = {
    "requested": len(jobs),
    "previously_completed": len(jobs) - len(pending),
    "newly_completed": len(pending) - len(failed),
    "failed": failed
}

(OUT / "completion_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY:")
print(json.dumps(summary, indent=2))
