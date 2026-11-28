#!/bin/bash

# MAGE: 增强版多专家PRAGA模型
# 技术: 图注意力 + 对比学习 + 温度缩放 + 2专家架构

mkdir -p results

DATASET=${1:-all}

# ============ HLN (10x, RNA+ADT) ============
run_hln() {
    echo "=== HLN 数据集 ==="
    python main_expert_enhanced.py \
        --file_fold ./Data/HLN/ \
        --data_type 10x \
        --n_clusters 10 \
        --num_experts 2 \
        --diversity_weight 0.005 \
        --contrastive_weight 0.1 \
        --temperature_lr_factor 0.2 \
        --init_k 10 --KNN_k 20 --alpha 0.9 \
        --cl_weight 1.0 --RNA_weight 5.0 --ADT_weight 5.0 --tau 2.0 \
        --vis_out_path results/HLN.png \
        --txt_out_path results/HLN.txt

    if [ $? -eq 0 ]; then
        python cal_matrics.py \
            --GT_path ./Data/HLN/GT_labels.txt \
            --our_path results/HLN.txt \
            --save_path results/HLN_metrics.txt
        echo "HLN done. Metrics:"
        cat results/HLN_metrics.txt
    else
        echo "HLN failed."
    fi
}

# ============ Mouse Brain (Spatial-epigenome-transcriptome, RNA+ATAC) ============
run_mb() {
    echo "=== Mouse Brain 数据集 ==="
    python main_expert_enhanced.py \
        --file_fold ./Data/Mouse_Brain/ \
        --data_type Spatial-epigenome-transcriptome \
        --n_clusters 14 \
        --num_experts 2 \
        --diversity_weight 0.005 \
        --contrastive_weight 0.1 \
        --temperature_lr_factor 0.2 \
        --init_k 14 --KNN_k 20 --alpha 0.9 \
        --cl_weight 1.0 --RNA_weight 1.0 --ADT_weight 10.0 --tau 2.0 \
        --vis_out_path results/MB.png \
        --txt_out_path results/MB.txt

    if [ $? -eq 0 ]; then
        python cal_matrics.py \
            --GT_path ./Data/Mouse_Brain/MB_cluster.txt \
            --our_path results/MB.txt \
            --save_path results/MB_metrics.txt
        echo "MB done. Metrics:"
        cat results/MB_metrics.txt
    else
        echo "MB failed."
    fi
}

# ============ 运行选择 ============
case $DATASET in
    hln)  run_hln ;;
    mb)   run_mb ;;
    all)  run_hln; echo ""; run_mb ;;
    *)    echo "Usage: bash run.sh [hln|mb|all]" ;;
esac
