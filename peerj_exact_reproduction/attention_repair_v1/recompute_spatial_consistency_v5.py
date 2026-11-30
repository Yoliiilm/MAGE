from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "final_audit"
OUT.mkdir(exist_ok=True)

sources = {
    "repaired_main": ROOT / "results",
    "final_controls": ROOT / "final_controls_v1",
    "original": ROOT.parent / "revision_source" / "revision_results",
}

rows = []
errors = []

for source, folder in sources.items():

    paths = sorted((folder / "embeddings").glob("*.npz"))

    print("\nSOURCE:", source, "FILES:", len(paths), flush=True)

    for path in paths:

        try:
            dataset = path.stem.split("_")[0]

            label_path = folder / "labels" / (path.stem + ".txt")
            json_path = folder / "json" / (path.stem + ".json")

            with np.load(path, allow_pickle=False) as data:
                spatial = np.asarray(data["spatial"])
                spot_ids = np.asarray(data["spot_ids"]).reshape(-1)
                embedding = np.asarray(data["embedding"])

            raw_labels = np.loadtxt(
                label_path, dtype=int, ndmin=1
            )

            if raw_labels.ndim != 1:
                raise ValueError("Unexpected label dimensions")

            n = len(raw_labels)

            if not (
                n == len(spatial)
                == len(spot_ids)
                == len(embedding)
            ):
                raise ValueError("Length mismatch")

            if len(np.unique(spot_ids)) != n:
                raise ValueError("Duplicate spot IDs")

            if not np.isfinite(spatial).all():
                raise ValueError("Invalid spatial coordinates")

            labels = raw_labels.copy()

            alignment = "original_row_order"

            if dataset == "SIM":

                ids = np.asarray([
                    int(str(s)[:4]) for s in spot_ids
                ], dtype=int)

                if not np.array_equal(
                    np.sort(ids), np.arange(n)
                ):
                    raise ValueError(
                        "Simulation IDs are not a complete permutation"
                    )

                labels = raw_labels[ids]

                alignment = "simulation_spot_id_mapping"

            k = 8

            nn = NearestNeighbors(n_neighbors=k + 1)
            nn.fit(spatial)

            idx = nn.kneighbors(return_distance=False)

            if np.any(idx == np.arange(n)[:, None]):
                raise ValueError("Self-neighbor detected")

            # Original implementation: neighbors 2-9.
            old_idx = idx[:, 1:]

            # Corrected implementation: neighbors 1-8.
            new_idx = idx[:, :k]

            unaligned_old = float(
                (raw_labels[old_idx]
                 == raw_labels[:, None]).mean()
            )

            old_purity = float(
                (labels[old_idx]
                 == labels[:, None]).mean()
            )

            new_purity = float(
                (labels[new_idx]
                 == labels[:, None]).mean()
            )

            recorded = np.nan

            if json_path.exists():
                with open(json_path, encoding="utf-8-sig") as f:
                    metrics = json.load(f)

                value = metrics.get("spatial_purity")

                if isinstance(value, (int, float)):
                    recorded = float(value)

            diff = old_purity - recorded

            verified = bool(
                np.isfinite(diff) and abs(diff) <= 1e-6
            )

            rows.append({
                "source": source,
                "dataset": dataset,
                "experiment": path.stem,
                "n_spots": n,
                "alignment_method": alignment,
                "recorded_purity": recorded,
                "unaligned_old_purity": unaligned_old,
                "recomputed_old_purity": old_purity,
                "corrected_purity": new_purity,
                "old_vs_recorded_difference": diff,
                "verified": verified
            })

            print(
                "OK", path.stem,
                "OLD:", round(old_purity, 6),
                "NEW:", round(new_purity, 6),
                "VERIFIED:", verified,
                flush=True
            )

        except Exception as exc:

            errors.append({
                "source": source,
                "file": path.name,
                "error": str(exc)
            })

            print("ERROR", path.name, str(exc), flush=True)

df = pd.DataFrame(rows)

df.to_csv(
    OUT / "spatial_consistency_v5.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(
    errors,
    columns=["source", "file", "error"]
).to_csv(
    OUT / "spatial_errors_v5.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n===== VALIDATION SUMMARY =====")

if not df.empty:

    summary = df.groupby(
        ["source", "dataset"]
    ).agg(
        total=("experiment", "count"),
        verified=("verified", "sum"),
        old_mean=("recomputed_old_purity", "mean"),
        corrected_mean=("corrected_purity", "mean")
    ).reset_index()

    print(summary.to_string(index=False))

    summary.to_csv(
        OUT / "spatial_summary_v5.csv",
        index=False,
        encoding="utf-8-sig"
    )

    bad = df.loc[~df["verified"]]

    bad.to_csv(
        OUT / "spatial_mismatch_v5.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nTOTAL VERIFIED:", int(df["verified"].sum()))
    print("TOTAL MISMATCH:", len(bad))
    print("MAX DIFFERENCE:",
          df["old_vs_recorded_difference"].abs().max())

print("SUCCESS:", len(rows))
print("FAILED:", len(errors))
print("OUTPUT:", OUT)
