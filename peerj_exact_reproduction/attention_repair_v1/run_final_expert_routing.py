from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.metrics import normalized_mutual_info_score

ROOT = Path(__file__).resolve().parent
INTER = ROOT / "results" / "interpretation"
EMB = ROOT / "results" / "embeddings"

OUT = ROOT / "final_audit" / "expert_routing_final"
OUT.mkdir(parents=True, exist_ok=True)

configs = {
    "HLN": 3,
    "MB": 2,
    "SIM": 1
}

usage_rows = []
routing_rows = []
domain_rows = []
attention_rows = []
errors = []

for ds, E in configs.items():

    for seed in range(2024, 2034):

        tag = (
            f"{ds}_mage_gat_moe_E{E}"
            f"_c0.500_d0.000_s{seed}"
        )

        try:

            path = INTER / (tag + ".npz")

            with np.load(path, allow_pickle=False) as a:
                gates = np.asarray(a["gates"], dtype=float)
                spatial = np.asarray(a["spatial"])
                reference = np.asarray(a["reference"]).reshape(-1)

            with np.load(
                EMB / (tag + ".npz"),
                allow_pickle=False
            ) as a:

                ids = a["spot_ids"].astype(str)

                assert np.array_equal(
                    spatial, a["spatial"]
                ), "Spatial coordinate mismatch"

            n = len(gates)

            assert gates.shape == (n, E)
            assert len(spatial) == len(reference) == len(ids) == n
            assert len(np.unique(ids)) == n
            assert np.isfinite(gates).all()
            assert np.all(gates >= 0)

            assert np.allclose(
                gates.sum(axis=1), 1,
                atol=1e-5, rtol=0
            ), "Invalid gate normalization"

            hard = gates.argmax(axis=1)

            soft_usage = gates.mean(axis=0)

            hard_usage = (
                np.bincount(hard, minlength=E) / n
            )

            entropy = -np.sum(
                gates * np.log(
                    np.clip(gates, 1e-15, 1)
                ),
                axis=1
            )

            if E > 1:

                normalized_entropy = entropy / np.log(E)

                association = normalized_mutual_info_score(
                    reference, hard
                )

            else:

                normalized_entropy = np.full(n, np.nan)
                association = np.nan

            for expert in range(E):

                usage_rows.append({
                    "dataset": ds,
                    "seed": seed,
                    "expert": expert,
                    "soft_usage": float(soft_usage[expert]),
                    "hard_usage": float(hard_usage[expert])
                })

            routing_rows.append({
                "dataset": ds,
                "seed": seed,
                "n_spots": n,
                "n_experts": E,
                "mean_routing_entropy": float(entropy.mean()),
                "normalized_routing_entropy": (
                    float(normalized_entropy.mean())
                    if E > 1 else np.nan
                ),
                "mean_max_gate": float(
                    gates.max(axis=1).mean()
                ),
                "expert_reference_nmi": association,
                "active_hard_experts": int(
                    np.count_nonzero(hard_usage)
                ),
                "maximum_hard_usage": float(
                    hard_usage.max()
                )
            })

            domains = np.unique(reference)

            for domain in domains:

                mask = reference == domain

                for expert in range(E):

                    domain_rows.append({
                        "dataset": ds,
                        "seed": seed,
                        "reference_domain": int(domain),
                        "expert": expert,
                        "n_spots": int(mask.sum()),
                        "mean_gate": float(
                            gates[mask, expert].mean()
                        ),
                        "hard_fraction": float(
                            (hard[mask] == expert).mean()
                        )
                    })

            n_modalities = 3 if ds == "SIM" else 2

            for modality in range(1, n_modalities + 1):

                ap = INTER / (
                    tag + f".attention{modality}.npz"
                )

                with np.load(
                    ap, allow_pickle=False
                ) as a:

                    ae = np.asarray(a["entropy"])
                    ane = np.asarray(a["normalized_entropy"])
                    degree = np.asarray(a["support_degree"])

                    assert ae.shape == (n,)
                    assert ane.shape == (n,)
                    assert degree.shape == (n,)

                    assert np.isfinite(ae).all()
                    assert np.isfinite(ane).all()

                    attention_rows.append({
                        "dataset": ds,
                        "seed": seed,
                        "modality": modality,
                        "mean_entropy": float(ae.mean()),
                        "mean_normalized_entropy": float(
                            ane.mean()
                        ),
                        "median_normalized_entropy": float(
                            np.median(ane)
                        ),
                        "low_entropy_fraction": float(
                            (ane < 0.01).mean()
                        ),
                        "high_entropy_fraction": float(
                            (ane > 0.95).mean()
                        ),
                        "mean_support_degree": float(
                            degree.mean()
                        ),
                        "zero_support_rows": int(
                            (degree == 0).sum()
                        )
                    })

            if seed == 2024:

                spot_df = pd.DataFrame({
                    "spot_id": ids,
                    "x": spatial[:, 0],
                    "y": spatial[:, 1],
                    "reference": reference,
                    "dominant_expert": hard,
                    "routing_entropy": entropy
                })

                for e in range(E):
                    spot_df[f"Expert_{e}"] = gates[:, e]

                spot_df.to_csv(
                    OUT / f"{ds}_routing_seed2024.csv",
                    index=False
                )

                if E > 1:

                    fig, ax = plt.subplots(
                        figsize=(6, 6)
                    )

                    p = ax.scatter(
                        spatial[:, 0],
                        spatial[:, 1],
                        c=hard,
                        cmap=plt.get_cmap("tab10", E),
                        vmin=-0.5,
                        vmax=E-0.5,
                        s=8,
                        linewidths=0
                    )

                    ax.set_title(
                        f"{ds}: Dominant expert"
                    )
                    ax.set_aspect("equal")
                    ax.invert_yaxis()
                    ax.axis("off")

                    cb = fig.colorbar(
                        p, ax=ax,
                        ticks=np.arange(E),
                        shrink=0.7
                    )

                    cb.set_ticklabels([
                        f"Expert {e}"
                        for e in range(E)
                    ])

                    for ext in ["png", "pdf"]:
                        fig.savefig(
                            OUT / f"{ds}_expert_map.{ext}",
                            dpi=300,
                            bbox_inches="tight"
                        )

                    plt.close(fig)

                    matrix = np.array([
                        gates[reference == d].mean(axis=0)
                        for d in domains
                    ])

                    fig, ax = plt.subplots(
                        figsize=(5, 6)
                    )

                    im = ax.imshow(
                        matrix,
                        cmap="viridis",
                        aspect="auto",
                        vmin=0,
                        vmax=1
                    )

                    ax.set_xticks(np.arange(E))
                    ax.set_xticklabels([
                        f"Expert {e}"
                        for e in range(E)
                    ])

                    ax.set_yticks(
                        np.arange(len(domains))
                    )
                    ax.set_yticklabels(domains)
                    ax.set_ylabel("Reference domain")

                    for i in range(len(domains)):
                        for j in range(E):
                            ax.text(
                                j, i,
                                f"{matrix[i,j]:.2f}",
                                ha="center",
                                va="center",
                                color=(
                                    "white"
                                    if matrix[i,j] < 0.5
                                    else "black"
                                ),
                                fontsize=8
                            )

                    fig.colorbar(
                        im, ax=ax,
                        label="Mean routing weight"
                    )

                    fig.tight_layout()

                    for ext in ["png", "pdf"]:
                        fig.savefig(
                            OUT / f"{ds}_expert_domain.{ext}",
                            dpi=300,
                            bbox_inches="tight"
                        )

                    plt.close(fig)

            print("OK", tag, flush=True)

        except Exception as exc:

            errors.append({
                "dataset": ds,
                "seed": seed,
                "error": str(exc)
            })

            print("ERROR", tag, str(exc), flush=True)

usage = pd.DataFrame(usage_rows)
routing = pd.DataFrame(routing_rows)
domains = pd.DataFrame(domain_rows)
attention = pd.DataFrame(attention_rows)

usage.to_csv(
    OUT / "expert_usage_all_seeds.csv",
    index=False
)

routing.to_csv(
    OUT / "routing_statistics_all_seeds.csv",
    index=False
)

domains.to_csv(
    OUT / "expert_domain_all_seeds.csv",
    index=False
)

attention.to_csv(
    OUT / "attention_statistics_all_seeds.csv",
    index=False
)

pd.DataFrame(
    errors,
    columns=["dataset", "seed", "error"]
).to_csv(
    OUT / "routing_errors.csv",
    index=False
)

if not usage.empty:

    usage_summary = usage.groupby(
        ["dataset", "expert"]
    ).agg(
        n_runs=("seed", "count"),
        soft_mean=("soft_usage", "mean"),
        soft_sd=("soft_usage", "std"),
        hard_mean=("hard_usage", "mean"),
        hard_sd=("hard_usage", "std")
    ).reset_index()

    usage_summary.to_csv(
        OUT / "expert_usage_summary.csv",
        index=False
    )

    print("\n===== EXPERT USAGE =====")
    print(usage_summary.to_string(index=False))

if not routing.empty:

    routing_summary = routing.groupby("dataset").agg(
        n_runs=("seed", "count"),
        entropy_mean=("normalized_routing_entropy", "mean"),
        entropy_sd=("normalized_routing_entropy", "std"),
        association_mean=("expert_reference_nmi", "mean"),
        association_sd=("expert_reference_nmi", "std"),
        max_gate_mean=("mean_max_gate", "mean"),
        dominant_usage_mean=("maximum_hard_usage", "mean")
    ).reset_index()

    routing_summary.to_csv(
        OUT / "routing_summary.csv",
        index=False
    )

    print("\n===== ROUTING SUMMARY =====")
    print(routing_summary.to_string(index=False))

if not attention.empty:

    attention_summary = attention.groupby(
        ["dataset", "modality"]
    ).agg(
        n_runs=("seed", "count"),
        entropy_mean=("mean_normalized_entropy", "mean"),
        entropy_sd=("mean_normalized_entropy", "std"),
        low_entropy_fraction=("low_entropy_fraction", "mean"),
        high_entropy_fraction=("high_entropy_fraction", "mean"),
        support_mean=("mean_support_degree", "mean"),
        zero_support_rows=("zero_support_rows", "sum")
    ).reset_index()

    attention_summary.to_csv(
        OUT / "attention_summary.csv",
        index=False
    )

    print("\n===== ATTENTION SUMMARY =====")
    print(attention_summary.to_string(index=False))

print("\n===== FINAL SUMMARY =====")
print("ROUTING RECORDS:", len(routing))
print("ATTENTION RECORDS:", len(attention))
print("FAILED:", len(errors))
print("OUTPUT:", OUT)
