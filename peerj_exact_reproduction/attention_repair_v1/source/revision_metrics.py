"""Metrics for the revision experiments.

Raw mutual information is not reported. It is not bounded by 1, so a column
labelled MI (%) and any average that mixes it with bounded scores are omitted.
"""
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    completeness_score,
    davies_bouldin_score,
    fowlkes_mallows_score,
    homogeneity_score,
    normalized_mutual_info_score,
    silhouette_score,
    v_measure_score,
)
from sklearn.neighbors import NearestNeighbors

def _as_int(labels):
    labels = np.asarray(labels)
    if labels.dtype.kind in "UOS":
        _, inv = np.unique(labels.astype(str), return_inverse=True)
        return inv.astype(int)
    return labels.astype(int)


def align_reference(data_type, obs_names, gt_path):
    gt = np.loadtxt(gt_path).astype(int)
    if data_type == "Simulation":
        ids = [int(str(name)[:4]) for name in obs_names]
        if max(ids) >= len(gt):
            raise ValueError(f"simulation index {max(ids)} outside {gt_path}")
        return np.asarray([gt[i] for i in ids], dtype=int)
    if len(gt) != len(obs_names):
        raise ValueError(f"{gt_path} has {len(gt)} labels, data has {len(obs_names)}")
    return gt


def _pair_f1_jaccard(pred, ref):
    """Pairwise F1 and Jaccard from the confusion matrix. Same definition as metric.py."""
    pred = _as_int(pred)
    ref = _as_int(ref)
    n_ref = int(ref.max()) + 1 if len(ref) else 0
    n_pred = int(pred.max()) + 1 if len(pred) else 0
    confusion = np.zeros((n_ref, n_pred), dtype=np.int64)
    np.add.at(confusion, (ref, pred), 1)

    def comb2(counts):
        counts = counts.astype(np.float64)
        return counts * (counts - 1.0) / 2.0

    tp = comb2(confusion).sum()
    fp = comb2(confusion.sum(axis=0)).sum() - tp
    fn = comb2(confusion.sum(axis=1)).sum() - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    jac = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return float(f1), float(jac)


def pair_scores(pred, ref):
    pred = _as_int(pred)
    ref = _as_int(ref)
    f1, jac = _pair_f1_jaccard(pred, ref)
    return {
        "ari": float(adjusted_rand_score(ref, pred)),
        "nmi": float(normalized_mutual_info_score(ref, pred)),
        "ami": float(adjusted_mutual_info_score(ref, pred)),
        "fmi": float(fowlkes_mallows_score(ref, pred)),
        "v_measure": float(v_measure_score(ref, pred)),
        "homogeneity": float(homogeneity_score(ref, pred)),
        "completeness": float(completeness_score(ref, pred)),
        "jaccard": jac,
        "f1": f1,
    }


def spatial_purity(spatial, labels, n_neighbors=8):
    labels = _as_int(labels)
    k = min(n_neighbors + 1, len(labels))
    idx = NearestNeighbors(n_neighbors=k).fit(np.asarray(spatial)).kneighbors(return_distance=False)[:, 1:]
    same = labels[idx] == labels[:, None]
    return float(same.mean())


def embedding_geometry(emb, pred, ref):
    pred = _as_int(pred)
    ref = _as_int(ref)
    x = np.asarray(emb, dtype=np.float64)
    out = {}
    if len(np.unique(pred)) > 1 and len(np.unique(pred)) < len(pred):
        out["silhouette_pred"] = float(silhouette_score(x, pred))
        out["calinski_harabasz_pred"] = float(calinski_harabasz_score(x, pred))
        out["davies_bouldin_pred"] = float(davies_bouldin_score(x, pred))
    if len(np.unique(ref)) > 1 and len(np.unique(ref)) < len(ref):
        out["silhouette_ref"] = float(silhouette_score(x, ref))
    return out


def per_class_recall(pred, ref):
    pred = _as_int(pred)
    ref = _as_int(ref)
    rows = []
    for cls in np.unique(ref):
        mask = ref == cls
        if mask.sum() == 0:
            continue
        votes = pred[mask]
        majority = np.bincount(votes).argmax()
        hit = pred == majority
        inter = np.logical_and(mask, hit).sum()
        union = np.logical_or(mask, hit).sum()
        rows.append({
            "reference_class": int(cls),
            "n": int(mask.sum()),
            "matched_cluster": int(majority),
            "recall": float((votes == majority).mean()),
            "jaccard": float(inter / max(union, 1)),
        })
    return rows


def _entropy_rows(prob):
    p = prob.clamp_min(1e-12)
    return -(p * p.log()).sum(dim=1)


def attention_report(attention, spatial, reference, n_neighbors=8, support=None):
    if os.environ.get('MAGE_INTERPRET_EXPORT'):
        from interpretation_export import corrected_attention
        return corrected_attention(attention, support, spatial, reference, n_neighbors)
    att = attention.detach().float().cpu()
    n = att.shape[0]
    ent = _entropy_rows(att)
    degree = (att > 1e-8).sum(dim=1).clamp_min(1).float()
    uniform = degree.log()
    k = min(n_neighbors + 1, n)
    idx = NearestNeighbors(n_neighbors=k).fit(np.asarray(spatial)).kneighbors(return_distance=False)[:, 1:]
    ref = _as_int(reference)
    cross, same = [], []
    spatial_mass = []
    att_np = att.numpy()
    for i in range(n):
        nbr = idx[i]
        spatial_mass.append(float(att_np[i, nbr].sum()))
        for j in nbr:
            weight = float(att_np[i, j])
            if ref[i] == ref[j]:
                same.append(weight)
            else:
                cross.append(weight)
    topk = min(20, n)
    top = torch.topk(att, k=topk, dim=1).indices.numpy()
    cross_top = np.array([np.mean(ref[top[i]] != ref[i]) for i in range(n)])
    counts = np.bincount(ref)
    chance = 1.0 - float(np.sum((counts / n) ** 2))
    return {
        "mean_entropy": float(ent.mean()),
        "mean_uniform_entropy": float(uniform.mean()),
        "entropy_over_uniform": float((ent / uniform).mean()),
        "mean_attention_within_domain_spatial_neighbor": float(np.mean(same)) if same else None,
        "mean_attention_across_boundary_spatial_neighbor": float(np.mean(cross)) if cross else None,
        "mean_attention_mass_on_spatial_neighbors": float(np.mean(spatial_mass)),
        "fraction_top20_attention_across_reference_boundary": float(cross_top.mean()),
        "chance_fraction_across_reference_boundary": chance,
        "n_boundary_pairs": int(len(cross)),
        "n_interior_pairs": int(len(same)),
    }


def modality_perturbation(mlp, embeddings):
    if not hasattr(mlp, "forward_expert"):
        return None
    cat = torch.cat(embeddings, dim=1)
    cuts = []
    start = 0
    for emb in embeddings:
        cuts.append((start, start + emb.shape[1]))
        start += emb.shape[1]
    report = []
    with torch.no_grad():
        for expert_idx in range(mlp.num_experts):
            full = mlp.forward_expert(cat, expert_idx)
            denom = full.norm(dim=1).clamp_min(1e-8)
            row = {"expert": int(expert_idx)}
            for modality, (lo, hi) in enumerate(cuts):
                masked = cat.clone()
                masked[:, lo:hi] = 0
                dropped = mlp.forward_expert(masked, expert_idx)
                row[f"relative_l2_drop_modality{modality + 1}"] = float(((full - dropped).norm(dim=1) / denom).mean())
            report.append(row)
    return report


def analyze_trained(trainer, spatial, reference):
    model = trainer.model
    model.eval()
    use_attention = bool(getattr(trainer, "use_attention", False))
    encoders = []
    if hasattr(model, "encoder_omics1"):
        encoders = [model.encoder_omics1, model.encoder_omics2]
    elif hasattr(model, "encoders"):
        encoders = list(model.encoders)
    gat_layers = []
    if use_attention:
        for enc in encoders:
            if hasattr(enc, "gat"):
                enc.gat.record_attention = True
                gat_layers.append(enc.gat)
    with torch.no_grad():
        if hasattr(trainer, "features_omics3"):
            results = model(
                trainer.features_omics1, trainer.features_omics2, trainer.features_omics3,
                trainer.adj_spatial_omics1, trainer.adj_feature_omics1,
                trainer.adj_spatial_omics2, trainer.adj_feature_omics2,
                trainer.adj_spatial_omics3, trainer.adj_feature_omics3,
            )
            embeddings = [results["emb_latent_omics1"], results["emb_latent_omics2"], results["emb_latent_omics3"]]
        else:
            results = model(
                trainer.features_omics1, trainer.features_omics2,
                trainer.adj_spatial_omics1, trainer.adj_feature_omics1,
                trainer.adj_spatial_omics2, trainer.adj_feature_omics2,
            )
            embeddings = [results["emb_latent_omics1"], results["emb_latent_omics2"]]
    report = {"fusion": getattr(trainer, "fusion", None), "use_attention": use_attention}
    if gat_layers:
        report["attention"] = {}
        for i, layer in enumerate(gat_layers):
            if getattr(layer, "last_attention", None) is not None:
                report["attention"][f"modality{i + 1}"] = attention_report(layer.last_attention, spatial, reference, support=getattr(layer, 'last_support', None))
                report["attention"][f"modality{i + 1}"]["repaired_empty_rows"] = getattr(layer, 'last_empty_rows', None)
                report["attention"][f"modality{i + 1}"]["isolated_self_only_rows"] = getattr(layer, 'last_isolated_rows', None)
            layer.last_attention = None
            layer.record_attention = False
    if getattr(trainer, "fusion", "moe") == "moe" and hasattr(model, "MLP"):
        report["modality_perturbation"] = modality_perturbation(model.MLP, embeddings)
        gates = results["gate_weights"].detach().cpu().numpy()
        route = gates.argmax(axis=1)
        report["routing_nmi_vs_reference"] = float(normalized_mutual_info_score(_as_int(reference), route))
        report["routing_ari_vs_reference"] = float(adjusted_rand_score(_as_int(reference), route))
        report["mean_gate_entropy"] = float(_entropy_rows(torch.tensor(gates)).mean())
        if os.environ.get('MAGE_INTERPRET_EXPORT'):
            destination = Path(os.environ['MAGE_INTERPRET_EXPORT'])
            destination.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(str(destination)+'.npz', gates=gates, spatial=np.asarray(spatial), reference=np.asarray(reference))
            torch.save(model.state_dict(), str(destination)+'.pt')
    return report


def _float_or_none(value):
    if value is None:
        return None
    if torch.is_tensor(value):
        return float(value.detach().cpu())
    return float(value)


def write_diverged_record(args, trainer, reason):
    """Keep a seed that produced a non-finite embedding in the table."""
    record = {
        "dataset": getattr(args, "dataset_name", ""),
        "data_type": getattr(args, "data_type", ""),
        "family": getattr(args, "family", "mage"),
        "encoder": getattr(args, "encoder", "gat"),
        "fusion": getattr(args, "fusion", "moe"),
        "num_experts": int(getattr(args, "num_experts", 0) or 0),
        "contrastive_weight": float(getattr(args, "contrastive_weight", 0.0) or 0.0),
        "diversity_weight": float(getattr(args, "diversity_weight", 0.0) or 0.0),
        "seed": int(getattr(args, "seed", 2024)),
        "patience": int(getattr(args, "patience", 0) or 0),
        "status": "diverged",
        "error": reason,
        "n_cells": None,
        "stopped_epoch": getattr(trainer, "stopped_epoch", None),
        "train_seconds": _float_or_none(getattr(trainer, "train_seconds", None)),
        "peak_gpu_mb": _float_or_none(getattr(trainer, "peak_gpu_mb", None)),
        "fusion_params": getattr(trainer, "fusion_params", None),
        "total_params": getattr(trainer, "total_params", None),
        "optimizer": getattr(trainer, "optimizer_name", None),
        "learning_rate": _float_or_none(getattr(trainer, "learning_rate", None)),
        "epochs_max": getattr(trainer, "epochs", None),
        "ari": None,
        "nmi": None,
        "ami": None,
        "spatial_purity": None,
        "silhouette_pred": None,
    }
    path = Path(args.metrics_json)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2))
    print(f"DIVERGED {path} {reason}", flush=True)
    return record


def write_run_record(args, adata, embedding, trainer):
    # Preserve fitted representations and exact spot order for later UMAP plots.
    from pathlib import Path
    artifact = Path(args.metrics_json).parent.parent / 'embeddings' / Path(args.metrics_json).stem
    artifact.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(artifact)+'.npz', embedding=np.asarray(embedding),
                        spatial=np.asarray(adata.obsm['spatial']),
                        spot_ids=np.asarray(adata.obs_names.astype(str),dtype=str))
    pred = _as_int(adata.obs["PRAGA"].to_numpy())
    ref = align_reference(args.data_type, adata.obs_names, args.gt_path)
    spatial = np.asarray(adata.obsm["spatial"])
    record = {
        "dataset": args.dataset_name,
        "model_revision": "attention_repair_v1",
        "data_type": args.data_type,
        "family": getattr(args, "family", "mage"),
        "encoder": getattr(args, "encoder", "gat"),
        "fusion": getattr(args, "fusion", "moe"),
        "num_experts": int(getattr(args, "num_experts", 0) or 0),
        "contrastive_weight": float(getattr(args, "contrastive_weight", 0.0) or 0.0),
        "diversity_weight": float(getattr(args, "diversity_weight", 0.0) or 0.0),
        "seed": int(getattr(args, "seed", 2024)),
        "patience": int(getattr(args, "patience", 0) or 0),
        "n_cells": int(adata.n_obs),
        "stopped_epoch": getattr(trainer, "stopped_epoch", None),
        "train_seconds": _float_or_none(getattr(trainer, "train_seconds", None)),
        "peak_gpu_mb": _float_or_none(getattr(trainer, "peak_gpu_mb", None)),
        "fusion_params": getattr(trainer, "fusion_params", None),
        "total_params": getattr(trainer, "total_params", None),
        "optimizer": getattr(trainer, "optimizer_name", "see-trainer"),
        "learning_rate": _float_or_none(getattr(trainer, "learning_rate", None)),
        "epochs_max": getattr(trainer, "epochs", None),
    }
    record.update(pair_scores(pred, ref))
    record["spatial_purity"] = spatial_purity(spatial, pred)
    record.update(embedding_geometry(embedding, pred, ref))
    if "RNA_clusters" in adata.obs.columns:
        rna = adata.obs["RNA_clusters"].astype(str).to_numpy()
        rna_scores = pair_scores(pred, rna)
        record["ari_rna_clusters"] = rna_scores["ari"]
        record["nmi_rna_clusters"] = rna_scores["nmi"]
    if "ATAC_clusters" in adata.obs.columns:
        atac = adata.obs["ATAC_clusters"].astype(str).to_numpy()
        atac_scores = pair_scores(pred, atac)
        record["ari_atac_clusters"] = atac_scores["ari"]
        record["nmi_atac_clusters"] = atac_scores["nmi"]
    record["reference_file"] = args.gt_path
    record["reference_role"] = getattr(args, "reference_role", "")
    if getattr(args, "analyze", False):
        record["per_class"] = per_class_recall(pred, ref)
        try:
            record["analysis"] = analyze_trained(trainer, spatial, ref)
        except Exception as exc:
            record["analysis_error"] = repr(exc)
            print(f"ANALYSIS_FAILED {exc}", flush=True)
    path = Path(args.metrics_json)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2))
    print(f"METRICS {path} ARI={record['ari']:.4f} NMI={record['nmi']:.4f} purity={record['spatial_purity']:.4f}", flush=True)
    return record
