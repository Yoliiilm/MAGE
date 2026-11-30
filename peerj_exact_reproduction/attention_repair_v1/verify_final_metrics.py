from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    adjusted_mutual_info_score,
    fowlkes_mallows_score
)
from sklearn.metrics.cluster import contingency_matrix

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
OUT = ROOT / "final_audit"
OUT.mkdir(exist_ok=True)

sources = {
    "repaired_main": ROOT / "results",
    "final_controls": ROOT / "final_controls_v1",
    "original": ROOT.parent / "revision_source" / "revision_results"
}

reference_files = {
    "HLN": PROJECT / "Data" / "HLN" / "GT_labels.txt",
    "MB": PROJECT / "Data" / "Mouse_Brain" / "MB_cluster.txt",
    "SIM": PROJECT / "Data" / "Simulation" / "GT.txt"
}

references = {
    ds: np.loadtxt(path, dtype=int).reshape(-1)
    for ds, path in reference_files.items()
}

def pairs(x):
    x = np.asarray(x, dtype=np.int64)
    return x * (x - 1) // 2

def compute_metrics(pred, ref):

    cm = contingency_matrix(ref, pred)

    tp = pairs(cm).sum()
    fp = pairs(cm.sum(axis=0)).sum() - tp
    fn = pairs(cm.sum(axis=1)).sum() - tp

    f1_den = 2 * tp + fp + fn
    jac_den = tp + fp + fn

    return {
        "ari": adjusted_rand_score(ref, pred),
        "nmi": normalized_mutual_info_score(ref, pred),
        "ami": adjusted_mutual_info_score(ref, pred),
        "fmi": fowlkes_mallows_score(ref, pred),
        "f1": 2 * tp / f1_den if f1_den else np.nan,
        "jaccard": tp / jac_den if jac_den else np.nan
    }

rows = []
errors = []

for source, folder in sources.items():

    for path in sorted(
        (folder / "embeddings").glob("*.npz")
    ):

        try:

            ds = path.stem.split("_")[0]

            label_path = folder / "labels" / (
                path.stem + ".txt"
            )

            json_path = folder / "json" / (
                path.stem + ".json"
            )

            pred = np.loadtxt(
                label_path, dtype=int, ndmin=1
            ).reshape(-1)

            with np.load(path, allow_pickle=False) as a:
                ids = np.asarray(a["spot_ids"]).reshape(-1)

            ref = references[ds].copy()

            if ds == "SIM":

                order = np.asarray([
                    int(str(s)[:4]) for s in ids
                ])

                if not np.array_equal(
                    np.sort(order), np.arange(len(ids))
                ):
                    raise ValueError("Invalid SIM IDs")

                pred = pred[order]
                ref = ref[order]

            if not len(pred) == len(ref) == len(ids):
                raise ValueError("Length mismatch")

            with open(json_path, encoding="utf-8-sig") as f:
                original = json.load(f)

            calculated = compute_metrics(pred, ref)

            for key, value in calculated.items():

                recorded = original.get(key)

                if recorded is None:
                    recorded = np.nan

                recorded = float(recorded)

                diff = value - recorded

                rows.append({
                    "source": source,
                    "dataset": ds,
                    "experiment": path.stem,
                    "metric": key,
                    "recorded": recorded,
                    "recomputed": value,
                    "difference": diff,
                    "verified": bool(
                        np.isfinite(diff)
                        and abs(diff) <= 1e-6
                    )
                })

        except Exception as exc:

            errors.append({
                "source": source,
                "experiment": path.stem,
                "error": str(exc)
            })

df = pd.DataFrame(rows)

df.to_csv(
    OUT / "final_metric_verification.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(
    errors,
    columns=["source", "experiment", "error"]
).to_csv(
    OUT / "final_metric_errors.csv",
    index=False,
    encoding="utf-8-sig"
)

if not df.empty:

    summary = df.groupby(
        ["source", "dataset", "metric"]
    ).agg(
        total=("verified", "count"),
        verified=("verified", "sum"),
        max_difference=(
            "difference",
            lambda x: x.abs().max()
        )
    ).reset_index()

    summary.to_csv(
        OUT / "final_metric_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    df.loc[~df["verified"]].to_csv(
        OUT / "final_metric_mismatches.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n===== METRIC SUMMARY =====")
    print(summary.to_string(index=False))

    print("\n===== FINAL VALIDATION =====")
    print("TOTAL CHECKS:", len(df))
    print("VERIFIED:", int(df["verified"].sum()))
    print("MISMATCH:", int((~df["verified"]).sum()))
    print("MAX DIFFERENCE:",
          df["difference"].abs().max())

print("FAILED FILES:", len(errors))
print("OUTPUT:", OUT)
