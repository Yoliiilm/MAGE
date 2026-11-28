import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
import torch
import pandas as pd
import scanpy as sc
import numpy as np
import argparse
import time
from PRAGA.preprocess import fix_seed
from PRAGA.preprocess import clr_normalize_each_cell, pca
from PRAGA.preprocess import construct_neighbor_graph, lsi
from PRAGA.Train_model_enhanced import TrainEnhanced
from PRAGA.utils import clustering

def main(args):
    # define device
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # read data - 保持原有逻辑不变
    if args.data_type in ['10x', 'SPOTS', 'Stereo-CITE-seq']:
        adata_omics1 = sc.read_h5ad(args.file_fold + 'adata_RNA.h5ad')
        adata_omics2 = sc.read_h5ad(args.file_fold + 'adata_ADT.h5ad')
    elif args.data_type == 'Spatial-epigenome-transcriptome':
        adata_omics1 = sc.read_h5ad(args.file_fold + 'adata_RNA.h5ad')
        adata_omics2 = sc.read_h5ad(args.file_fold + 'adata_peaks_normalized.h5ad')
    elif args.data_type == 'Simulation':
        adata_omics1 = sc.read_h5ad(args.file_fold + 'adata_RNA.h5ad')
        adata_omics2 = sc.read_h5ad(args.file_fold + 'adata_ADT.h5ad')
        adata_omics3 = sc.read_h5ad(args.file_fold + 'adata_ATAC.h5ad')

    adata_omics1.var_names_make_unique()
    adata_omics2.var_names_make_unique()
    if args.data_type == 'Simulation':
        adata_omics3.var_names_make_unique()

    # Fix random seed
    random_seed = int(getattr(args, 'seed', 2024))
    fix_seed(random_seed)

    # Preprocess - 保持原有预处理逻辑完全不变
    if args.data_type == '10x':
        # RNA
        sc.pp.filter_genes(adata_omics1, min_cells=10)
        sc.pp.highly_variable_genes(adata_omics1, flavor="seurat_v3", n_top_genes=3000)
        sc.pp.normalize_total(adata_omics1, target_sum=1e4)
        sc.pp.log1p(adata_omics1)
        sc.pp.scale(adata_omics1)
        adata_omics1_high = adata_omics1[:, adata_omics1.var['highly_variable']]
        adata_omics1.obsm['feat'] = pca(adata_omics1_high, n_comps=adata_omics2.n_vars - 1)
        # Protein
        adata_omics2 = clr_normalize_each_cell(adata_omics2)
        sc.pp.scale(adata_omics2)
        adata_omics2.obsm['feat'] = pca(adata_omics2, n_comps=adata_omics2.n_vars - 1)
        data = construct_neighbor_graph(adata_omics1, adata_omics2, datatype=args.data_type, Arg=args)
    elif args.data_type == 'Spatial-epigenome-transcriptome':
        # RNA
        sc.pp.filter_genes(adata_omics1, min_cells=10)
        sc.pp.filter_cells(adata_omics1, min_genes=200)
        sc.pp.highly_variable_genes(adata_omics1, flavor="seurat_v3", n_top_genes=3000)
        sc.pp.normalize_total(adata_omics1, target_sum=1e4)
        sc.pp.log1p(adata_omics1)
        sc.pp.scale(adata_omics1)
        adata_omics1_high = adata_omics1[:, adata_omics1.var['highly_variable']]
        adata_omics1.obsm['feat'] = pca(adata_omics1_high, n_comps=50)
        # ATAC
        adata_omics2 = adata_omics2[
            adata_omics1.obs_names].copy()  # .obsm['X_lsi'] represents the dimension reduced feature
        if 'X_lsi' not in adata_omics2.obsm.keys():
            sc.pp.highly_variable_genes(adata_omics2, flavor="seurat_v3", n_top_genes=3000)
            lsi(adata_omics2, use_highly_variable=False, n_components=51)
        adata_omics2.obsm['feat'] = adata_omics2.obsm['X_lsi'].copy()
        data = construct_neighbor_graph(adata_omics1, adata_omics2, datatype=args.data_type, Arg=args)
    elif args.data_type == 'SPOTS':
        # RNA
        sc.pp.filter_genes(adata_omics1, min_cells=10)
        sc.pp.highly_variable_genes(adata_omics1, flavor="seurat_v3", n_top_genes=3000)
        sc.pp.normalize_total(adata_omics1, target_sum=1e4)
        sc.pp.log1p(adata_omics1)
        sc.pp.scale(adata_omics1)
        adata_omics1_high = adata_omics1[:, adata_omics1.var['highly_variable']]
        adata_omics1.obsm['feat'] = pca(adata_omics1_high, n_comps=adata_omics2.n_vars - 1)
        # Protein
        adata_omics2 = clr_normalize_each_cell(adata_omics2)
        sc.pp.scale(adata_omics2)
        adata_omics2.obsm['feat'] = pca(adata_omics2, n_comps=adata_omics2.n_vars - 1)
        data = construct_neighbor_graph(adata_omics1, adata_omics2, datatype=args.data_type, Arg=args)
    elif args.data_type == 'Stereo-CITE-seq':
        # RNA
        sc.pp.filter_genes(adata_omics1, min_cells=10)
        sc.pp.filter_cells(adata_omics1, min_genes=80)
        sc.pp.filter_genes(adata_omics2, min_cells=50)
        adata_omics2 = adata_omics2[adata_omics1.obs_names].copy()
        sc.pp.highly_variable_genes(adata_omics1, flavor="seurat_v3", n_top_genes=3000)
        sc.pp.normalize_total(adata_omics1, target_sum=1e4)
        sc.pp.log1p(adata_omics1)
        adata_omics1_high = adata_omics1[:, adata_omics1.var['highly_variable']]
        adata_omics1.obsm['feat'] = pca(adata_omics1_high, n_comps=adata_omics2.n_vars - 1)
        # Protein
        adata_omics2 = clr_normalize_each_cell(adata_omics2)
        adata_omics2.obsm['feat'] = pca(adata_omics2, n_comps=adata_omics2.n_vars - 1)
        data = construct_neighbor_graph(adata_omics1, adata_omics2, datatype=args.data_type, Arg=args)
    elif args.data_type == 'Simulation':
        n_protein = adata_omics2.n_vars
        sc.pp.highly_variable_genes(adata_omics1, flavor="seurat_v3", n_top_genes=3000)
        sc.pp.normalize_total(adata_omics1, target_sum=1e4)
        sc.pp.log1p(adata_omics1)
        adata_omics1_high = adata_omics1[:, adata_omics1.var['highly_variable']]
        adata_omics1.obsm['feat'] = pca(adata_omics1_high, n_comps=n_protein)
        # Protein
        adata_omics2 = clr_normalize_each_cell(adata_omics2)
        adata_omics2.obsm['feat'] = pca(adata_omics2, n_comps=n_protein)
        # ATAC
        sc.pp.highly_variable_genes(adata_omics3, flavor="seurat_v3", n_top_genes=3000)
        lsi(adata_omics3, use_highly_variable=False, n_components=n_protein + 1)
        adata_omics3.obsm['feat'] = adata_omics3.obsm['X_lsi'].copy()

        from PRAGA.preprocess_3M import construct_neighbor_graph as construct_neighbor_graph_3M
        data = construct_neighbor_graph_3M(adata_omics1, adata_omics2, adata_omics3)
    else:
        assert 0

    # define model - 使用增强版多专家模型
    family = getattr(args, 'family', 'auto')
    use_attention = getattr(args, 'encoder', 'gat') != 'gcn'
    if args.data_type == 'Simulation' and family == 'mage':
        from PRAGA.mage3 import Train3MAGE
        print("使用三模态 MAGE")
        model = Train3MAGE(
            data, datatype=args.data_type, device=device, Arg=args,
            random_seed=random_seed,
            use_attention=use_attention,
            fusion=getattr(args, 'fusion', 'moe'),
            num_experts=args.num_experts,
            diversity_weight=args.diversity_weight,
            contrastive_weight=args.contrastive_weight,
            patience=int(getattr(args, 'patience', 0) or 0),
        )
    elif args.data_type == 'Simulation':
        # 原发布入口：模拟数据走 PRAGA 的三模态训练器
        from PRAGA.Train_model_3M import Train_3M
        model = Train_3M(data, datatype=args.data_type, device=device, Arg=args, random_seed=random_seed)
        model.optimizer_name = 'SGD'
        model.fusion = 'mlp'
        model.use_attention = False
    else:
        # 使用增强版多专家模型
        print(f"🚀 使用增强版多专家PRAGA模型")
        print(f"✨ 新技术: 图注意力 + 对比学习 + 温度缩放")
        model = TrainEnhanced(
            data, 
            datatype=args.data_type, 
            device=device, 
            random_seed=random_seed,
            num_experts=args.num_experts,
            diversity_weight=args.diversity_weight,
            contrastive_weight=args.contrastive_weight,
            temperature_lr_factor=args.temperature_lr_factor,
            use_attention=use_attention,
            fusion=getattr(args, 'fusion', 'moe'),
            patience=int(getattr(args, 'patience', 20)),
            Arg=args
        )

    start_time = time.time()

    # train model
    try:
        output = model.train()
    except ValueError as exc:
        if getattr(args, 'metrics_json', None) and 'NaN' in str(exc):
            from revision_metrics import write_diverged_record
            model.train_seconds = float(time.time() - start_time)
            if torch.cuda.is_available():
                model.peak_gpu_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
            write_diverged_record(args, model, f"nonfinite during training: {exc}".splitlines()[0][:500])
            return
        raise

    end_time = time.time()

    print("训练时间: ", end_time - start_time)
    if not getattr(model, 'train_seconds', None):
        model.train_seconds = float(end_time - start_time)
    if not getattr(model, 'peak_gpu_mb', None) and torch.cuda.is_available():
        model.peak_gpu_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
    if getattr(args, 'metrics_json', None) and not np.isfinite(output['PRAGA']).all():
        from revision_metrics import write_diverged_record
        write_diverged_record(args, model, "nonfinite embedding after training")
        return

    adata = adata_omics1.copy()
    adata.obsm['emb_latent_omics1'] = output['emb_latent_omics1'].copy()
    adata.obsm['emb_latent_omics2'] = output['emb_latent_omics2'].copy()
    adata.obsm['PRAGA'] = output['PRAGA'].copy()

    # 添加专家信息（如果有的话）
    if 'expert_outputs' in output:
        for i, expert_emb in enumerate(output['expert_outputs']):
            adata.obsm[f'Expert_{i}'] = expert_emb.copy()
        
        # 添加门控权重
        if 'gate_weights' in output:
            gate_weights = output['gate_weights']
            for i in range(gate_weights.shape[1]):
                adata.obs[f'gate_weight_expert_{i}'] = gate_weights[:, i]
        
        # 添加多层特征（如果有的话）
        if 'feat_embeding1' in output:
            adata.obsm['feat_embedding1_layer1'] = output['feat_embeding1'].copy()
            adata.obsm['feat_embedding2_layer1'] = output['feat_embeding2'].copy()

    # Clustering - 保持原有逻辑
    tool = 'mclust' # mclust, leiden, and louvain
    clustering(adata, key='PRAGA', add_key='PRAGA', n_clusters=args.n_clusters, method=tool, use_pca=True, random_seed=random_seed)

    label = adata.obs['PRAGA']

    if args.data_type == 'Simulation':
        ids = label.index.astype(str).str[:4]
        int_list = [int(num_str) for num_str in ids]
        list = [-1 for i in range(len(int_list))]
        for i in range(len(int_list)):
            list[int_list[i]] = label[i]
        spot_size = 60
    else:
        list = label.tolist()
        spot_size = 20

    # Save results - 保持原有逻辑
    output_file = args.txt_out_path
    with open(output_file, 'w') as f:
        for num in list:
            f.write(f"{num}\n")

    # 如果是增强版专家模型，保存详细分析
    if 'expert_outputs' in output and 'gate_weights' in output:
        # 增强版专家分析
        if hasattr(model, 'get_enhanced_analysis'):
            enhanced_analysis = model.get_enhanced_analysis()
        
        expert_analysis_file = args.txt_out_path.replace('.txt', '_enhanced_analysis.txt')
        gate_weights = output['gate_weights']
        expert_usage = gate_weights.mean(axis=0)
        
        with open(expert_analysis_file, 'w') as f:
            f.write("=== 增强版多专家PRAGA分析 ===\n")
            f.write(f"专家数量: {args.num_experts}\n")
            f.write(f"多样性权重: {args.diversity_weight}\n")
            f.write(f"对比学习权重: {args.contrastive_weight}\n")
            f.write(f"温度学习率因子: {args.temperature_lr_factor}\n")
            
            if 'temperature' in output:
                f.write(f"最终温度: {output['temperature']:.4f}\n")
            
            f.write("专家使用频率:\n")
            for i, usage in enumerate(expert_usage):
                f.write(f"  Expert {i}: {usage:.4f}\n")
            
            if hasattr(model, 'get_enhanced_analysis') and 'enhanced_analysis' in locals():
                f.write(f"专家多样性分数: {enhanced_analysis['diversity_score']:.4f}\n")
                f.write(f"有效多样性: {enhanced_analysis['effective_diversity']:.4f}\n")

    if getattr(args, 'metrics_json', None):
        from revision_metrics import write_run_record
        if not getattr(model, 'train_seconds', None):
            model.train_seconds = float(end_time - start_time)
        if not getattr(model, 'peak_gpu_mb', None) and torch.cuda.is_available():
            model.peak_gpu_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
        write_run_record(args, adata, output['PRAGA'], model)

    # visualization - 保持原有可视化逻辑
    if getattr(args, 'skip_vis', False):
        return
    if args.data_type == 'Stereo-CITE-seq':
        adata.obsm['spatial'][:, 1] = -1 * adata.obsm['spatial'][:, 1]
    elif args.data_type == 'SPOTS':
        # flip tissue image
        adata.obsm['spatial'] = np.rot90(np.rot90(np.rot90(np.array(adata.obsm['spatial'])).T).T).T
        adata.obsm['spatial'][:, 1] = -1 * adata.obsm['spatial'][:, 1]

    import matplotlib.pyplot as plt
    fig, ax_list = plt.subplots(1, 2, figsize=(7, 3))
    sc.pp.neighbors(adata, use_rep='PRAGA', n_neighbors=500)
    sc.tl.umap(adata)

    sc.pl.umap(adata, color='PRAGA', ax=ax_list[0], title='Enhanced PRAGA', s=spot_size, show=False)
    sc.pl.embedding(adata, basis='spatial', color='PRAGA', ax=ax_list[1], title='Enhanced PRAGA', s=spot_size, show=False)

    plt.tight_layout(w_pad=0.3)
    plt.savefig(args.vis_out_path)

    print(f"🎉 增强版训练完成！结果已保存到：")
    print(f"  📊 聚类结果: {args.txt_out_path}")
    print(f"  📈 可视化: {args.vis_out_path}")
    if 'expert_outputs' in output:
        expert_analysis_file = args.txt_out_path.replace('.txt', '_enhanced_analysis.txt')
        print(f"  🔬 增强分析: {expert_analysis_file}")
        
        if 'temperature' in output:
            print(f"  🌡️  最终温度: {output['temperature']:.4f}")
        
        if 'best_loss' in output:
            print(f"  📉 最佳损失: {output['best_loss']:.6f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='增强版多专家PRAGA - 图注意力 + 对比学习 + 温度缩放')
    parser.add_argument('--file_fold', type=str,
                        help='Path to data folder')
    parser.add_argument('--data_type', type=str,
                        choices=['10x', 'Spatial-epigenome-transcriptome', 'SPOTS', 'Stereo-CITE-seq', 'Simulation'],
                        help='data_type')
    parser.add_argument('--n_clusters', type=int,
                        help='n_clusters for clustering')
    
    # 专家相关参数
    parser.add_argument('--num_experts', type=int, default=3, help='专家数量')
    parser.add_argument('--diversity_weight', type=float, default=0.01, help='多样性损失权重')
    
    # 增强版新参数
    parser.add_argument('--contrastive_weight', type=float, default=0.5, help='对比学习权重')
    parser.add_argument('--temperature_lr_factor', type=float, default=0.1, help='温度参数学习率因子')

    parser.add_argument('--init_k', type=int, default=10, help='init k')
    parser.add_argument('--KNN_k', type=int, default=20, help='KNN_k')
    parser.add_argument('--alpha', type=float, default=0.9, help='init k')
    parser.add_argument('--cl_weight', type=float, default=1, help='weight')
    parser.add_argument('--RNA_weight', type=float, default=5, help='weight')
    parser.add_argument('--ADT_weight', type=float, default=5, help='weight')
    parser.add_argument('--tau', type=float, default=2, help='temperature')
    parser.add_argument('--vis_out_path', type=str, default='results/enhanced_praga.png', help='vis_out_path')
    parser.add_argument('--txt_out_path', type=str, default='results/enhanced_praga.txt', help='txt_out_path')
    parser.add_argument('--seed', type=int, default=2024)
    parser.add_argument('--encoder', type=str, default='gat', choices=['gat', 'gcn'])
    parser.add_argument('--fusion', type=str, default='moe', choices=['moe', 'mlp', 'matched'])
    parser.add_argument('--family', type=str, default='auto', choices=['auto', 'mage'])
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--skip_vis', action='store_true')
    parser.add_argument('--analyze', action='store_true')
    parser.add_argument('--metrics_json', type=str, default='')
    parser.add_argument('--gt_path', type=str, default='')
    parser.add_argument('--dataset_name', type=str, default='')
    parser.add_argument('--reference_role', type=str, default='')
    args = parser.parse_args()
    main(args) 