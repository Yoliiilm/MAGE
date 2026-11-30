import torch
import time
import copy
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import torch.optim.lr_scheduler as lr_scheduler
from tqdm import tqdm
from .model_expert_enhanced import Encoder_overall_Enhanced, EnhancedDiversityLoss
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import kneighbors_graph
from .preprocess import adjacent_matrix_preprocessing
from .optimal_clustering_HLN import R5

class Parametered_Graph(nn.Module):
    def __init__(self, adj, device):
        super(Parametered_Graph, self).__init__()
        self.adj = adj
        self.device = device

        n = self.adj.shape[0]
        self.paramed_adj_omics = nn.Parameter(torch.FloatTensor(n, n))
        self.paramed_adj_omics.data.copy_(self.adj)

    def forward(self, A=None):
        if A is None:
            adj = (self.paramed_adj_omics + self.paramed_adj_omics.t()) / 2
        else:
            adj = (A + A.t()) / 2

        adj = nn.ReLU(inplace=True)(adj)
        normalized_adj = self._normalize(adj.to(self.device) + torch.eye(adj.shape[0]).to(self.device))
        return normalized_adj.to(self.device)

    def _normalize(self, mx):
        rowsum = mx.sum(1)
        r_inv = rowsum.pow(-1/2).flatten()
        r_inv[torch.isinf(r_inv)] = 0.
        r_mat_inv = torch.diag(r_inv)
        mx = r_mat_inv @ mx
        mx = mx @ r_mat_inv
        return mx

class TrainEnhanced:
    """增强版多专家PRAGA训练类：图注意力 + 对比学习 + 温度缩放"""
    def __init__(self, 
        data,
        datatype,
        device,
        random_seed=2024,
        dim_input=3000,
        dim_output=64,
        num_experts=3,
        diversity_weight=0.01,
        contrastive_weight=0.5,  # 对比学习权重
        temperature_lr_factor=0.1,  # 温度参数学习率因子
        use_attention=True,
        fusion='moe',
        patience=20,
        Arg=None
        ):

        self.data = data.copy()
        self.datatype = datatype
        self.device = device
        self.random_seed = random_seed
        self.dim_input = dim_input
        self.dim_output = dim_output
        self.num_experts = num_experts
        self.diversity_weight = diversity_weight
        self.contrastive_weight = contrastive_weight
        self.temperature_lr_factor = temperature_lr_factor
        self.use_attention = use_attention
        self.fusion = fusion
        self.patience = patience
        self.optimizer_name = 'AdamW'
        self.peak_gpu_mb = 0.0
        self.train_seconds = 0.0
        self.stopped_epoch = None
        self.fusion_params = None
        self.total_params = None
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        
        # adj - 保持原有逻辑不变
        self.adata_omics1 = self.data['adata_omics1']
        self.adata_omics2 = self.data['adata_omics2']
        self.adj = adjacent_matrix_preprocessing(self.adata_omics1, self.adata_omics2)
        self.adj_spatial_omics1 = self.adj['adj_spatial_omics1'].to_dense().to(self.device)
        self.adj_spatial_omics2 = self.adj['adj_spatial_omics2'].to_dense().to(self.device)
        self.adj_feature_omics1 = self.adj['adj_feature_omics1'].to_dense().to(self.device)
        self.adj_feature_omics2 = self.adj['adj_feature_omics2'].to_dense().to(self.device)

        self.paramed_adj_omics1 = Parametered_Graph(self.adj_feature_omics1, self.device).to(self.device)
        self.paramed_adj_omics2 = Parametered_Graph(self.adj_feature_omics2, self.device).to(self.device)

        self.adj_feature_omics1_copy = copy.deepcopy(self.adj_feature_omics1)
        self.adj_feature_omics2_copy = copy.deepcopy(self.adj_feature_omics2)

        self.EMA_coeffi = 0.9
        self.K = 5
        self.T = 4
        self.arg = Arg

        self.clustering = R5(self.datatype, self.arg)
        
        # feature - 保持原有逻辑不变
        self.features_omics1 = torch.FloatTensor(self.adata_omics1.obsm['feat'].copy()).to(self.device)
        self.features_omics2 = torch.FloatTensor(self.adata_omics2.obsm['feat'].copy()).to(self.device)
        
        self.n_cell_omics1 = self.adata_omics1.n_obs
        self.n_cell_omics2 = self.adata_omics2.n_obs
        
        # dimension of input feature
        self.dim_input1 = self.features_omics1.shape[1]
        self.dim_input2 = self.features_omics2.shape[1]
        self.dim_output1 = self.dim_output
        self.dim_output2 = self.dim_output
        
        # 训练参数设置 - 保持原有设置不变
        if self.datatype == 'SPOTS':
           self.epochs = 200
           self.weight_factors = [Arg.RNA_weight, Arg.ADT_weight]
           self.weight_decay = 5e-3
           self.learning_rate = 0.01
           
        elif self.datatype == 'Stereo-CITE-seq':
           self.epochs = 300
           self.weight_factors = [Arg.RNA_weight, Arg.ADT_weight]
           self.weight_decay = 5e-2
           self.learning_rate = 0.01
           
        elif self.datatype == '10x':
           self.learning_rate = 0.01
           self.epochs = 30
           self.weight_factors = [Arg.RNA_weight, Arg.ADT_weight]
           self.weight_decay = 5e-3
           self.EMA_coeffi = Arg.alpha
            
        elif self.datatype == 'Spatial-epigenome-transcriptome': 
           self.epochs = 300
           self.weight_factors = [Arg.RNA_weight, Arg.ADT_weight]
           self.learning_rate = 0.01
           self.weight_decay = 5e-2
    
    def train(self):
        """训练增强版多专家模型"""
        
        # 使用增强版多专家模型（内存优化）
        from .preprocess import fix_seed
        fix_seed(self.random_seed)
        train_start = time.time()
        try:
            # 尝试使用完整的图注意力
            self.model = Encoder_overall_Enhanced(
                self.dim_input1, 
                self.dim_output1, 
                self.dim_input2, 
                self.dim_output2,
                num_experts=self.num_experts,
                dropout=0.1,
                use_attention=self.use_attention,
                fusion=self.fusion,
            ).to(self.device)
            print("✅ 使用完整图注意力模式" if self.use_attention else "✅ 使用 GCN 编码器")
            print(f"融合模块: {self.fusion}")
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print("⚠️ 内存不足，切换到轻量级模式")
                torch.cuda.empty_cache()  # 清理GPU缓存
                self.model = Encoder_overall_Enhanced(
                    self.dim_input1, 
                    self.dim_output1, 
                    self.dim_input2, 
                    self.dim_output2,
                    num_experts=self.num_experts,
                    dropout=0.1,
                    use_attention=False,  # 使用简单GCN
                    fusion=self.fusion,
                ).to(self.device)
                self.use_attention = False
            else:
                raise e
        
        # 增强版多样性损失
        self.diversity_loss_fn = EnhancedDiversityLoss(
            diversity_weight=self.diversity_weight,
            contrastive_weight=0.1
        )
        
        # 分组优化器：对温度参数使用不同学习率
        model_params = []
        temperature_params = []
        
        for name, param in self.model.named_parameters():
            if 'temperature' in name:
                temperature_params.append(param)
            else:
                model_params.append(param)
        
        # 主优化器
        self.optimizer = torch.optim.AdamW([
            {'params': model_params, 'lr': self.learning_rate, 'weight_decay': self.weight_decay},
            {'params': temperature_params, 'lr': self.learning_rate * self.temperature_lr_factor, 'weight_decay': 0},
            {'params': self.paramed_adj_omics1.parameters(), 'lr': self.learning_rate, 'weight_decay': self.weight_decay},
            {'params': self.paramed_adj_omics2.parameters(), 'lr': self.learning_rate, 'weight_decay': self.weight_decay}
        ])
        
        # 学习率调度器：余弦退火
        scheduler = lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=self.epochs, eta_min=self.learning_rate * 0.01)
        
        # 损失权重调度（随训练进行调整对比学习权重）
        def get_contrastive_weight(epoch):
            # 前期更重视重构，后期更重视对比学习
            progress = epoch / self.epochs
            return self.contrastive_weight * (0.1 + 0.9 * progress)
        
        self.model.train()
        
        print(f"开始训练增强版多专家PRAGA模型，专家数量：{self.num_experts}")
        print(f"新技术：图注意力 + 对比学习 + 温度缩放")
        
        best_loss = float('inf')
        patience_counter = 0
        patience = 20
        
        for epoch in tqdm(range(self.epochs)):
            self.model.train()
            
            # 内存监控和错误处理
            try:
                results = self.model(
                    self.features_omics1, 
                    self.features_omics2, 
                    self.adj_spatial_omics1, 
                    self.adj_feature_omics1, 
                    self.adj_spatial_omics2, 
                    self.adj_feature_omics2
                )
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print(f"⚠️ Epoch {epoch}: GPU内存不足，尝试优化...")
                    torch.cuda.empty_cache()
                    
                    # 尝试切换到更节省内存的模式
                    if hasattr(self.model, 'encoder_omics1') and self.model.encoder_omics1.use_attention:
                        print("🔄 切换到GCN模式以节省内存...")
                        self.model.encoder_omics1.use_attention = False
                        self.model.encoder_omics2.use_attention = False
                        
                        # 再次尝试前向传播
                        results = self.model(
                            self.features_omics1, 
                            self.features_omics2, 
                            self.adj_spatial_omics1, 
                            self.adj_feature_omics1, 
                            self.adj_spatial_omics2, 
                            self.adj_feature_omics2
                        )
                    else:
                        print("❌ 即使在GCN模式下也内存不足，请尝试减少数据规模")
                        raise e
                else:
                    raise e

            # 1. 原有的重构损失
            self.loss_recon_omics1 = F.mse_loss(self.features_omics1, results['emb_recon_omics1'])
            self.loss_recon_omics2 = F.mse_loss(self.features_omics2, results['emb_recon_omics2'])
            recon_loss = self.weight_factors[0]*self.loss_recon_omics1 + self.weight_factors[1]*self.loss_recon_omics2

            # 2. 图正则化损失
            updated_adj_omics1 = self.paramed_adj_omics1()
            updated_adj_omics2 = self.paramed_adj_omics2()
            loss_fro = (torch.norm(updated_adj_omics1 - self.adj_feature_omics1_copy.detach(), p='fro') +
                        torch.norm(updated_adj_omics2 - self.adj_feature_omics2_copy.detach(), p='fro'))/2

            # 3. 聚类损失
            clustering_loss = self.clustering(results['emb_latent_combined'], epoch)
            if not isinstance(clustering_loss, torch.Tensor):
                clustering_loss = torch.tensor(clustering_loss, device=recon_loss.device)

            # 4. 跨模态对比学习损失
            current_contrastive_weight = get_contrastive_weight(epoch)
            cross_modal_loss = current_contrastive_weight * results['cross_modal_loss']

            # 5. 增强版多样性损失
            diversity_loss = self.diversity_loss_fn(results)

            # 总损失
            total_loss = recon_loss + clustering_loss + loss_fro + cross_modal_loss + diversity_loss

            # 反向传播
            self.optimizer.zero_grad()
            total_loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            scheduler.step()

            # 更新邻接矩阵 (EMA)
            with torch.no_grad():
                self.adj_feature_omics1_copy = (
                    self.EMA_coeffi * self.adj_feature_omics1_copy + 
                    (1 - self.EMA_coeffi) * updated_adj_omics1.detach()
                )
                self.adj_feature_omics2_copy = (
                    self.EMA_coeffi * self.adj_feature_omics2_copy + 
                    (1 - self.EMA_coeffi) * updated_adj_omics2.detach()
                )

            # 记录最佳模型
            if total_loss.item() < best_loss:
                best_loss = total_loss.item()
                patience_counter = 0
                self.best_model_state = copy.deepcopy(self.model.state_dict())
            else:
                patience_counter += 1

            # 早停。patience<=0 表示跑满预定轮数，供多种子比较使用。
            if self.patience and patience_counter >= self.patience:
                print(f"早停在epoch {epoch}")
                self.stopped_epoch = int(epoch)
                break

            # 打印进度
            if epoch % 10 == 0:
                # 安全地获取损失值
                recon_val = recon_loss.item() if hasattr(recon_loss, 'item') else float(recon_loss)
                cluster_val = clustering_loss.item() if hasattr(clustering_loss, 'item') else float(clustering_loss)
                fro_val = loss_fro.item() if hasattr(loss_fro, 'item') else float(loss_fro)
                cross_modal_val = cross_modal_loss.item() if hasattr(cross_modal_loss, 'item') else float(cross_modal_loss)
                diversity_val = diversity_loss.item() if hasattr(diversity_loss, 'item') else float(diversity_loss)
                
                print(f"Epoch {epoch}: recon={recon_val:.4f}, cluster={cluster_val:.4f}, "
                      f"fro={fro_val:.4f}, contrastive={cross_modal_val:.4f}, diversity={diversity_val:.4f}")
                
                # 打印门控信息
                gate_weights = results['gate_weights'].mean(dim=0)
                temperature = results['temperature']
                gate_str = ', '.join([f'E{i}: {w:.3f}' for i, w in enumerate(gate_weights)])
                print(f"门控: {gate_str}, 温度: {temperature:.2f}")

        if self.stopped_epoch is None:
            self.stopped_epoch = int(self.epochs - 1)
        self.train_seconds = float(time.time() - train_start)
        self.fusion_params = int(getattr(self.model, 'fusion_params', 0))
        self.total_params = int(sum(p.numel() for p in self.model.parameters()))
        if torch.cuda.is_available():
            self.peak_gpu_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2))

        # 加载最佳模型
        if hasattr(self, 'best_model_state'):
            self.model.load_state_dict(self.best_model_state)

        print("增强版多专家模型训练完成!\n")

        start_time = time.time()
    
        with torch.no_grad():
            self.model.eval()
            results = self.model(
                self.features_omics1, 
                self.features_omics2, 
                self.adj_spatial_omics1, 
                self.adj_feature_omics1, 
                self.adj_spatial_omics2, 
                self.adj_feature_omics2
            )

        end_time = time.time()
        print("推理时间: ", end_time - start_time)

        # 归一化输出
        emb_omics1 = F.normalize(results['emb_latent_omics1'], p=2, eps=1e-12, dim=1)  
        emb_omics2 = F.normalize(results['emb_latent_omics2'], p=2, eps=1e-12, dim=1)
        emb_combined = F.normalize(results['emb_latent_combined'], p=2, eps=1e-12, dim=1)

        A_no_diag = self.paramed_adj_omics2().cpu().detach().clone()
        A_no_diag.fill_diagonal_(0)
        
        # 输出结果，包含增强信息
        output = {
            'emb_latent_omics1': emb_omics1.detach().cpu().numpy(),
            'emb_latent_omics2': emb_omics2.detach().cpu().numpy(),
            'PRAGA': emb_combined.detach().cpu().numpy(),
            'adj_feature_omics1': self.adj_feature_omics1.detach().cpu().numpy(),
            'expert_outputs': [expert_out.detach().cpu().numpy() for expert_out in results['expert_outputs']],
            'gate_weights': results['gate_weights'].detach().cpu().numpy(),
            'temperature': results['temperature'],
            'best_loss': best_loss,
            # 多层特征
            'feat_embeding1': results['feat_embeding1'].detach().cpu().numpy(),
            'feat_embeding2': results['feat_embeding2'].detach().cpu().numpy()
        }
        
        return output
    
    def get_enhanced_analysis(self):
        """增强版专家分析"""
        self.model.eval()
        
        with torch.no_grad():
            results = self.model(
                self.features_omics1,
                self.features_omics2,
                self.adj_spatial_omics1,
                self.adj_feature_omics1_copy,
                self.adj_spatial_omics2,
                self.adj_feature_omics2_copy
            )
        
        expert_outputs = results['expert_outputs']
        attention_weights = results['gate_weights']
        temperature = results['temperature']
        
        # 计算专家间的相似度
        similarities = {}
        for i in range(len(expert_outputs)):
            for j in range(i+1, len(expert_outputs)):
                emb_i = F.normalize(expert_outputs[i], p=2, dim=1)
                emb_j = F.normalize(expert_outputs[j], p=2, dim=1)
                similarity = torch.mean(torch.sum(emb_i * emb_j, dim=1)).item()
                similarities[f'Expert{i}-Expert{j}'] = similarity
        
        # 专家使用统计
        expert_usage = attention_weights.mean(dim=0)
        expert_std = attention_weights.std(dim=0)
        
        # 温度分析
        effective_diversity = 1.0 / temperature if temperature > 0 else 0
        
        analysis = {
            'expert_similarities': similarities,
            'expert_usage_mean': expert_usage.cpu().numpy(),
            'expert_usage_std': expert_std.cpu().numpy(),
            'temperature': temperature,
            'effective_diversity': effective_diversity,
            'diversity_score': 1 - np.mean(list(similarities.values()))
        }
        
        print("=== 增强版专家分析结果 ===")
        print(f"专家多样性分数: {analysis['diversity_score']:.4f}")
        print(f"温度参数: {analysis['temperature']:.4f}")
        print(f"有效多样性: {analysis['effective_diversity']:.4f}")
        print("专家使用频率 (均值±标准差):")
        for i, (mean, std) in enumerate(zip(analysis['expert_usage_mean'], analysis['expert_usage_std'])):
            print(f"  Expert {i}: {mean:.4f}±{std:.4f}")
        print("专家间相似度:")
        for pair, sim in analysis['expert_similarities'].items():
            print(f"  {pair}: {sim:.4f}")
            
        return analysis 