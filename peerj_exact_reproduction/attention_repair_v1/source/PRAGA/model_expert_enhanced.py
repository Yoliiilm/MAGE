import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import os
from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module
from .model import Encoder, Decoder

class GraphAttentionLayer(nn.Module):
    """内存优化的图注意力层"""
    def __init__(self, in_features, out_features, dropout=0.1, alpha=0.2, chunk_size=512):
        super(GraphAttentionLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dropout = dropout
        self.alpha = alpha
        self.chunk_size = chunk_size  # 分块大小，避免内存溢出

        self.W = nn.Parameter(torch.empty(size=(in_features, out_features)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)
        
        # 使用更简单的注意力机制
        self.a1 = nn.Parameter(torch.empty(size=(out_features, 1)))
        self.a2 = nn.Parameter(torch.empty(size=(out_features, 1)))
        nn.init.xavier_uniform_(self.a1.data, gain=1.414)
        nn.init.xavier_uniform_(self.a2.data, gain=1.414)

        self.leakyrelu = nn.LeakyReLU(self.alpha)

    @staticmethod
    def effective_support(adj, spatial_adj=None):
        support = adj > 0
        empty = ~support.any(dim=1)
        if spatial_adj is not None:
            spatial = spatial_adj.to_dense() if spatial_adj.is_sparse else spatial_adj
            support = torch.where(empty[:, None], spatial > 0, support)
        isolated = ~support.any(dim=1)
        support = support | torch.diag(isolated)
        return support, empty, isolated

    def forward(self, h, adj, spatial_adj=None):
        Wh = torch.mm(h, self.W)  # h.shape: (N, in_features), Wh.shape: (N, out_features)
        N = Wh.size()[0]
        support, empty, isolated = self.effective_support(adj, spatial_adj)
        
        # 内存优化的注意力计算
        if N <= self.chunk_size:
            # 小图直接计算
            e = self._compute_attention_efficient(Wh)
        else:
            # 大图分块计算
            e = self._compute_attention_chunked(Wh, support)
            
        attention = e.masked_fill(~support, float('-inf'))
        attention = F.softmax(attention, dim=1)
        if getattr(self, "record_attention", False):
            self.last_attention = attention.detach()
            if os.environ.get('MAGE_INTERPRET_EXPORT'):
                self.last_support = support.detach()
                self.last_empty_rows = int(empty.sum().item())
                self.last_isolated_rows = int(isolated.sum().item())
        attention = F.dropout(attention, self.dropout, training=self.training)
        h_prime = torch.matmul(attention, Wh)

        return h_prime

    def _compute_attention_efficient(self, Wh):
        """内存高效的注意力计算"""
        N = Wh.size()[0]
        
        # 计算自注意力分数：||Wi + Wj||
        Wh1 = torch.matmul(Wh, self.a1).expand(N, N)  # [N, N]
        Wh2 = torch.matmul(Wh, self.a2).expand(N, N).transpose(0, 1)  # [N, N]
        
        e = Wh1 + Wh2  # [N, N]
        return self.leakyrelu(e)
    
    def _compute_attention_chunked(self, Wh, adj):
        """分块计算注意力，节省内存"""
        N = Wh.size()[0]
        device = Wh.device
        
        # 预计算
        Wh1_vec = torch.matmul(Wh, self.a1).squeeze(-1)  # [N]
        Wh2_vec = torch.matmul(Wh, self.a2).squeeze(-1)  # [N]
        
        # 分块计算注意力矩阵
        e = torch.zeros(N, N, device=device)
        
        for i in range(0, N, self.chunk_size):
            end_i = min(i + self.chunk_size, N)
            for j in range(0, N, self.chunk_size):
                end_j = min(j + self.chunk_size, N)
                
                # 只计算邻接矩阵中有连接的部分
                chunk_adj = adj[i:end_i, j:end_j]
                if (chunk_adj > 0).any():
                    chunk_e = Wh1_vec[i:end_i].unsqueeze(1) + Wh2_vec[j:end_j].unsqueeze(0)
                    e[i:end_i, j:end_j] = self.leakyrelu(chunk_e)
        
        return e

class EnhancedEncoder(Module):
    """内存优化的增强编码器：轻量级图注意力 + 多层特征"""
    def __init__(self, in_feat, out_feat, dropout=0.1, use_attention=True):
        super(EnhancedEncoder, self).__init__()
        self.in_feat = in_feat
        self.out_feat = out_feat
        self.dropout = dropout
        self.use_attention = use_attention

        if use_attention:
            # 轻量级图注意力（单层，减少内存消耗）
            self.gat = GraphAttentionLayer(in_feat, out_feat, dropout, chunk_size=256)
        else:
            # 回退到简单GCN
            self.gcn_weight = nn.Parameter(torch.FloatTensor(in_feat, out_feat))
            nn.init.xavier_uniform_(self.gcn_weight)
        
        # 残差连接的线性层
        self.residual = nn.Linear(in_feat, out_feat) if in_feat != out_feat else nn.Identity()
        
        # 层归一化
        self.layer_norm = nn.LayerNorm(out_feat)
        
    def forward(self, feat, adj, spatial_adj=None):
        if self.use_attention:
            # 图注意力路径
            h = self.gat(feat, adj, spatial_adj)
        else:
            # 简单GCN路径（更节省内存）
            feat_proj = torch.mm(feat, self.gcn_weight)
            h = torch.spmm(adj, feat_proj) if adj.is_sparse else torch.mm(adj, feat_proj)
        
        h = F.elu(h)
        h = F.dropout(h, self.dropout, training=self.training)
        
        # 残差连接
        residual = self.residual(feat)
        output = h + residual
        
        # 层归一化
        output = self.layer_norm(output)
        
        return h, output  # 返回中间特征和最终特征

class ContrastiveLoss(nn.Module):
    """对比学习损失"""
    def __init__(self, temperature=0.5, base_temperature=0.07):
        super(ContrastiveLoss, self).__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature

    def forward(self, features1, features2):
        """
        Args:
            features1: 模态1的特征 [batch_size, feature_dim]
            features2: 模态2的特征 [batch_size, feature_dim]
        """
        device = features1.device
        batch_size = features1.shape[0]

        # 归一化特征
        features1 = F.normalize(features1, dim=1)
        features2 = F.normalize(features2, dim=1)

        # 计算相似度矩阵
        # 正样本：同一个细胞的两个模态
        # 负样本：不同细胞的模态
        
        # anchor: features1, positive: features2 (同一批次内的对应)
        # 计算 features1 与 features2 的相似度
        logits_aa = torch.matmul(features1, features1.T) / self.temperature
        logits_bb = torch.matmul(features2, features2.T) / self.temperature
        logits_ab = torch.matmul(features1, features2.T) / self.temperature
        logits_ba = torch.matmul(features2, features1.T) / self.temperature

        # 去除对角线（自己与自己的相似度）
        mask = torch.eye(batch_size, device=device).bool()
        logits_aa = logits_aa.masked_fill(mask, -float('inf'))
        logits_bb = logits_bb.masked_fill(mask, -float('inf'))

        # 正样本标签（对角线位置）
        labels = torch.arange(batch_size, device=device)

        # 计算两个方向的对比损失
        # features1 -> features2
        logits_a = torch.cat([logits_ab, logits_aa], dim=1)
        loss_a = F.cross_entropy(logits_a, labels)

        # features2 -> features1  
        logits_b = torch.cat([logits_ba, logits_bb], dim=1)
        loss_b = F.cross_entropy(logits_b, labels)

        return (loss_a + loss_b) / 2

class TemperatureScaledGating(nn.Module):
    """温度缩放门控网络"""
    def __init__(self, input_size, num_experts, hidden_size=64):
        super(TemperatureScaledGating, self).__init__()
        self.num_experts = num_experts
        
        self.gate_network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, num_experts)
        )
        
        # 可学习的温度参数
        self.temperature = nn.Parameter(torch.ones(1) * 5.0)
        
        # 专家重要性权重
        self.expert_importance = nn.Parameter(torch.ones(num_experts))
        
    def forward(self, x):
        logits = self.gate_network(x)
        
        # 应用专家重要性权重
        logits = logits * self.expert_importance.unsqueeze(0)
        
        # 温度缩放
        scaled_logits = logits / torch.clamp(self.temperature, min=0.1, max=10.0)
        
        # 计算注意力权重
        weights = F.softmax(scaled_logits, dim=-1)
        
        return weights, self.temperature.item()

class EnhancedMultiExpertMLP(nn.Module):
    """增强版多专家MLP：对比学习 + 温度缩放"""
    def __init__(self, input_size, hidden_size, output_size, num_experts=3):
        super(EnhancedMultiExpertMLP, self).__init__()
        self.num_experts = num_experts
        
        # 专家网络（保留第一个专家为原始架构）
        self.experts = nn.ModuleList()
        
        # 第一个专家：原始架构
        self.experts.append(nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.Linear(hidden_size, output_size)
        ))
        
        # 其他专家：增强架构
        for i in range(1, num_experts):
            if i == 1:
                # 第二个专家：添加残差连接
                expert = nn.ModuleList([
                    nn.Linear(input_size, hidden_size),
                    nn.ReLU(),
                    nn.Linear(hidden_size, output_size),
                    nn.Linear(input_size, output_size)  # 残差连接
                ])
            else:
                # 第三个专家：更深的网络
                expert = nn.Sequential(
                    nn.Linear(input_size, hidden_size),
                    nn.ReLU(),
                    nn.Linear(hidden_size, hidden_size // 2),
                    nn.ReLU(),
                    nn.Linear(hidden_size // 2, output_size)
                )
            self.experts.append(expert)
        
        # 温度缩放门控网络
        self.gating = TemperatureScaledGating(input_size, num_experts)
        
        # 对比学习损失
        self.contrastive_loss = ContrastiveLoss(temperature=0.5)
        
    def forward_expert(self, x, expert_idx):
        """单个专家的前向传播"""
        if expert_idx == 0:
            return self.experts[0](x)
        elif expert_idx == 1 and isinstance(self.experts[1], nn.ModuleList):
            # 第二个专家带残差连接
            h = self.experts[1][0](x)  # Linear
            h = self.experts[1][1](h)  # ReLU
            h = self.experts[1][2](h)  # Linear
            residual = self.experts[1][3](x)  # 残差
            return h + residual
        else:
            return self.experts[expert_idx](x)
    
    def forward(self, x):
        # 专家输出
        expert_outputs = []
        for i in range(self.num_experts):
            output = self.forward_expert(x, i)
            expert_outputs.append(output)
        
        expert_stack = torch.stack(expert_outputs, dim=1)  # [batch, num_experts, output_dim]
        
        # 温度缩放门控
        gate_weights, temperature = self.gating(x)
        gate_weights = gate_weights.unsqueeze(-1)  # [batch, num_experts, 1]
        
        # 加权融合
        if self.num_experts == 1:
            output = expert_outputs[0]
        else:
            output = (expert_stack * gate_weights).sum(dim=1)  # [batch, output_dim]
        
        # 计算专家间的对比损失（用于多样性）
        contrastive_div_loss = 0
        if len(expert_outputs) >= 2:
            contrastive_div_loss = self.contrastive_loss(expert_outputs[0], expert_outputs[1])
            if len(expert_outputs) >= 3:
                contrastive_div_loss += self.contrastive_loss(expert_outputs[0], expert_outputs[2])
                contrastive_div_loss += self.contrastive_loss(expert_outputs[1], expert_outputs[2])
                contrastive_div_loss /= 3
        
        return {
            'output': output,
            'expert_outputs': expert_outputs,
            'gate_weights': gate_weights.squeeze(-1),
            'temperature': temperature,
            'contrastive_div_loss': contrastive_div_loss
        }

def _fusion_pack(output, expert_outputs, gate_weights, temperature, contrastive_div_loss):
    return {
        'output': output,
        'expert_outputs': expert_outputs,
        'gate_weights': gate_weights,
        'temperature': temperature,
        'contrastive_div_loss': contrastive_div_loss,
    }

class PlainFusion(nn.Module):
    """PRAGA's two-layer MLP. No gate and no expert branch."""
    def __init__(self, input_size, hidden_size, output_size):
        super(PlainFusion, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out = self.fc2(self.fc1(x))
        gate = torch.ones(x.shape[0], 1, device=x.device, dtype=x.dtype)
        zero = torch.zeros((), device=x.device, dtype=x.dtype)
        return _fusion_pack(out, [out], gate, 1.0, zero)

class WideFusion(nn.Module):
    """Single fusion MLP sized to match the MoE parameter count."""
    def __init__(self, input_size, hidden_size, output_size):
        super(WideFusion, self).__init__()
        mid = max(int(hidden_size) // 2, 8)
        self.net = nn.Sequential(
            nn.Linear(input_size, int(hidden_size)),
            nn.ReLU(),
            nn.Linear(int(hidden_size), mid),
            nn.ReLU(),
            nn.Linear(mid, output_size),
        )

    def forward(self, x):
        out = self.net(x)
        gate = torch.ones(x.shape[0], 1, device=x.device, dtype=x.dtype)
        zero = torch.zeros((), device=x.device, dtype=x.dtype)
        return _fusion_pack(out, [out], gate, 1.0, zero)

def _n_params(module):
    return sum(p.numel() for p in module.parameters())

def build_fusion(fusion, input_size, hidden_size, output_size, num_experts):
    """Return (module, parameter count, description)."""
    if fusion == 'mlp':
        module = PlainFusion(input_size, hidden_size, output_size)
        return module, _n_params(module)
    if fusion == 'matched':
        reference = EnhancedMultiExpertMLP(input_size, hidden_size, output_size, num_experts)
        target = _n_params(reference)
        del reference
        width = hidden_size
        module = WideFusion(input_size, width, output_size)
        while _n_params(module) < target and width < 8192:
            width += 16
            module = WideFusion(input_size, width, output_size)
        module.matched_width = width
        module.matched_target = target
        return module, _n_params(module)
    module = EnhancedMultiExpertMLP(input_size, hidden_size, output_size, num_experts)
    return module, _n_params(module)

class Encoder_overall_Enhanced(Module):
    """增强版PRAGA编码器：图注意力 + 对比学习 + 温度缩放"""
    def __init__(self, dim_in_feat_omics1, dim_out_feat_omics1, dim_in_feat_omics2, dim_out_feat_omics2, 
                 num_experts=3, dropout=0.1, use_attention=True, fusion='moe'):
        super(Encoder_overall_Enhanced, self).__init__()
        self.dim_in_feat_omics1 = dim_in_feat_omics1
        self.dim_in_feat_omics2 = dim_in_feat_omics2
        self.dim_out_feat_omics1 = dim_out_feat_omics1
        self.dim_out_feat_omics2 = dim_out_feat_omics2
        self.num_experts = num_experts
        self.dropout = dropout
        self.use_attention = use_attention
        self.fusion = fusion

        # 保持原有的卷积层
        self.conv1X1_omics1 = nn.Conv2d(in_channels=2, out_channels=1, kernel_size=1, stride=1, padding=0)
        self.conv1X1_omics2 = nn.Conv2d(in_channels=2, out_channels=1, kernel_size=1, stride=1, padding=0)

        self.MLP, self.fusion_params = build_fusion(
            fusion,
            self.dim_out_feat_omics1 * 2,
            self.dim_out_feat_omics1,
            self.dim_out_feat_omics1,
            num_experts,
        )
        
        # 增强编码器（可选图注意力）
        self.encoder_omics1 = EnhancedEncoder(self.dim_in_feat_omics1, self.dim_out_feat_omics1, dropout, use_attention)
        self.decoder_omics1 = Decoder(self.dim_out_feat_omics1, self.dim_in_feat_omics1)
        self.encoder_omics2 = EnhancedEncoder(self.dim_in_feat_omics2, self.dim_out_feat_omics2, dropout, use_attention)
        self.decoder_omics2 = Decoder(self.dim_out_feat_omics2, self.dim_in_feat_omics2)
        
        # 跨模态对比学习
        self.cross_modal_contrastive = ContrastiveLoss(temperature=0.7)
        
    def forward(self, features_omics1, features_omics2, adj_spatial_omics1, adj_feature_omics1, adj_spatial_omics2, adj_feature_omics2):

        _adj_spatial_omics1 = adj_spatial_omics1.unsqueeze(0)  
        _adj_feature_omics1 = adj_feature_omics1.unsqueeze(0) 

        _adj_spatial_omics2 = adj_spatial_omics2.unsqueeze(0)  
        _adj_feature_omics2 = adj_feature_omics2.unsqueeze(0)  

        cat_adj_omics1 = torch.cat((_adj_spatial_omics1, _adj_feature_omics1), dim=0)
        cat_adj_omics2 = torch.cat((_adj_spatial_omics2, _adj_feature_omics2), dim=0)

        adj_feature_omics1 = self.conv1X1_omics1(cat_adj_omics1).squeeze(0)
        adj_feature_omics2 = self.conv1X1_omics2(cat_adj_omics2).squeeze(0)

        # 增强编码
        feat_embeding1, emb_latent_omics1 = self.encoder_omics1(features_omics1, adj_feature_omics1, adj_spatial_omics1)
        feat_embeding2, emb_latent_omics2 = self.encoder_omics2(features_omics2, adj_feature_omics2, adj_spatial_omics2)

        # 计算跨模态对比损失
        cross_modal_loss = self.cross_modal_contrastive(emb_latent_omics1, emb_latent_omics2)

        # 增强版多专家融合
        cat_emb_latent = torch.cat((emb_latent_omics1, emb_latent_omics2), dim=1)
        mlp_result = self.MLP(cat_emb_latent)
        emb_latent_combined = mlp_result['output']

        emb_recon_omics1 = self.decoder_omics1(emb_latent_combined, adj_spatial_omics1)
        emb_recon_omics2 = self.decoder_omics2(emb_latent_combined, adj_spatial_omics2)

        results = {
            'emb_latent_omics1': emb_latent_omics1,
            'emb_latent_omics2': emb_latent_omics2,
            'emb_latent_combined': emb_latent_combined,
            'emb_recon_omics1': emb_recon_omics1,
            'emb_recon_omics2': emb_recon_omics2,
            'expert_outputs': mlp_result['expert_outputs'],
            'gate_weights': mlp_result['gate_weights'],
            'temperature': mlp_result['temperature'],
            'cross_modal_loss': cross_modal_loss,
            'contrastive_div_loss': mlp_result['contrastive_div_loss'],
            # 多层特征用于分析
            'feat_embeding1': feat_embeding1,
            'feat_embeding2': feat_embeding2
        }
        
        return results

class EnhancedDiversityLoss(nn.Module):
    """增强版多样性损失：结合对比学习和传统多样性约束"""
    def __init__(self, diversity_weight=0.01, contrastive_weight=0.1):
        super(EnhancedDiversityLoss, self).__init__()
        self.diversity_weight = diversity_weight
        self.contrastive_weight = contrastive_weight
        
    def forward(self, model_output):
        expert_outputs = model_output['expert_outputs']
        
        if len(expert_outputs) < 2:
            return torch.tensor(0.0, device=expert_outputs[0].device)
        
        total_loss = 0
        
        # 1. 传统多样性损失（保守版本）
        expert_0 = F.normalize(expert_outputs[0], p=2, dim=1)
        
        for i in range(1, len(expert_outputs)):
            expert_i = F.normalize(expert_outputs[i], p=2, dim=1)
            similarity = torch.mean(torch.sum(expert_0 * expert_i, dim=1))
            if similarity > 0.85:  # 稍微放松阈值
                total_loss += self.diversity_weight * (similarity - 0.85)
        
        # 2. 对比学习多样性损失
        if 'contrastive_div_loss' in model_output:
            total_loss += self.contrastive_weight * model_output['contrastive_div_loss']
        
        return total_loss 
