"""Three-modality MAGE trainer used for the simulation benchmark.

The released simulation path calls PRAGA's Train_3M and never builds the
mixture-of-experts fusion. This trainer keeps that reconstruction objective
and swaps in the MAGE encoder and fusion so the simulation ablation compares
like with like.
"""
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from .model_3M import Decoder
from .model_expert_enhanced import EnhancedEncoder, EnhancedDiversityLoss, build_fusion
from .preprocess import fix_seed
from .Train_model_3M import Train_3M


class Encoder3(nn.Module):
    def __init__(self, dims_in, dim_out, use_attention=True, fusion='moe', num_experts=3, dropout=0.1):
        super().__init__()
        self.use_attention = use_attention
        self.fusion = fusion
        self.num_experts = num_experts
        self.conv = nn.ModuleList([
            nn.Conv2d(in_channels=2, out_channels=1, kernel_size=1, stride=1, padding=0)
            for _ in range(3)
        ])
        self.encoders = nn.ModuleList([
            EnhancedEncoder(dims_in[i], dim_out, dropout, use_attention) for i in range(3)
        ])
        self.decoders = nn.ModuleList([
            Decoder(dim_out, dims_in[i]) for i in range(3)
        ])
        self.MLP, self.fusion_params = build_fusion(
            fusion, dim_out * 3, dim_out, dim_out, num_experts
        )
        self.cross_modal_contrastive = None

    def _mix(self, conv, adj_spatial, adj_feature):
        cat = torch.cat((adj_spatial.unsqueeze(0), adj_feature.unsqueeze(0)), dim=0)
        return conv(cat).squeeze(0)

    def forward(self, x1, x2, x3, adj_s1, adj_f1, adj_s2, adj_f2, adj_s3, adj_f3):
        adj1 = self._mix(self.conv[0], adj_s1, adj_f1)
        adj2 = self._mix(self.conv[1], adj_s2, adj_f2)
        adj3 = self._mix(self.conv[2], adj_s3, adj_f3)
        _, e1 = self.encoders[0](x1, adj1, adj_s1)
        _, e2 = self.encoders[1](x2, adj2, adj_s2)
        _, e3 = self.encoders[2](x3, adj3, adj_s3)
        fused = self.MLP(torch.cat((e1, e2, e3), dim=1))
        return {
            'emb_latent_omics1': e1,
            'emb_latent_omics2': e2,
            'emb_latent_omics3': e3,
            'emb_latent_combined': fused['output'],
            'emb_recon_omics1': self.decoders[0](fused['output'], adj_s1),
            'emb_recon_omics2': self.decoders[1](fused['output'], adj_s2),
            'emb_recon_omics3': self.decoders[2](fused['output'], adj_s3),
            'expert_outputs': fused['expert_outputs'],
            'gate_weights': fused['gate_weights'],
            'temperature': fused['temperature'],
            'contrastive_div_loss': fused['contrastive_div_loss'],
        }


class Train3MAGE(Train_3M):
    def __init__(self, data, datatype, device, Arg=None, random_seed=2024,
                 use_attention=True, fusion='moe', num_experts=3,
                 diversity_weight=0.005, contrastive_weight=0.1, patience=0):
        super().__init__(data, datatype=datatype, device=device, random_seed=random_seed, Arg=Arg)
        self.use_attention = use_attention
        self.fusion = fusion
        self.num_experts = num_experts
        self.diversity_weight = diversity_weight
        self.contrastive_weight = contrastive_weight
        self.patience = patience
        self.peak_gpu_mb = 0.0
        self.train_seconds = 0.0
        self.stopped_epoch = None
        self.fusion_params = None
        self.total_params = None
        self.optimizer_name = 'AdamW'

    def train(self):
        from .model_expert_enhanced import ContrastiveLoss
        fix_seed(self.random_seed)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        start = time.time()
        self.model = Encoder3(
            [self.dim_input1, self.dim_input2, self.dim_input3],
            self.dim_output,
            use_attention=self.use_attention,
            fusion=self.fusion,
            num_experts=self.num_experts,
        ).to(self.device)
        self.model.cross_modal_contrastive = ContrastiveLoss(temperature=0.7).to(self.device)
        diversity_fn = EnhancedDiversityLoss(self.diversity_weight, contrastive_weight=0.1)
        params = [p for p in self.model.parameters()]
        params += list(self.paramed_adj_omics1.parameters())
        params += list(self.paramed_adj_omics2.parameters())
        params += list(self.paramed_adj_omics3.parameters())
        self.optimizer = torch.optim.AdamW(params, lr=self.learning_rate, weight_decay=self.weight_decay)
        self.model.train()
        best = float('inf')
        stall = 0
        for epoch in range(self.epochs):
            self.model.train()
            results = self.model(
                self.features_omics1, self.features_omics2, self.features_omics3,
                self.adj_spatial_omics1, self.adj_feature_omics1,
                self.adj_spatial_omics2, self.adj_feature_omics2,
                self.adj_spatial_omics3, self.adj_feature_omics3,
            )
            recon = (
                self.weight_factors[0] * F.mse_loss(self.features_omics1, results['emb_recon_omics1'])
                + self.weight_factors[1] * F.mse_loss(self.features_omics2, results['emb_recon_omics2'])
                + self.weight_factors[2] * F.mse_loss(self.features_omics3, results['emb_recon_omics3'])
            )
            dpcl = self.clustering(results['emb_latent_combined'], epoch)
            if not isinstance(dpcl, torch.Tensor):
                dpcl = torch.tensor(float(dpcl), device=self.device)
            updated = [
                self.paramed_adj_omics1.normalize(),
                self.paramed_adj_omics2.normalize(),
                self.paramed_adj_omics3.normalize(),
            ]
            copies = [
                self.adj_feature_omics1_copy,
                self.adj_feature_omics2_copy,
                self.adj_feature_omics3_copy,
            ]
            loss_adj = sum(torch.norm(u - c.detach(), p='fro') for u, c in zip(updated, copies)) / 3
            pairs = [
                (results['emb_latent_omics1'], results['emb_latent_omics2']),
                (results['emb_latent_omics1'], results['emb_latent_omics3']),
                (results['emb_latent_omics2'], results['emb_latent_omics3']),
            ]
            cross = sum(self.model.cross_modal_contrastive(a, b) for a, b in pairs) / 3
            div = diversity_fn(results)
            loss = recon + dpcl + loss_adj + self.contrastive_weight * cross + div
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            with torch.no_grad():
                self.adj_feature_omics1 = self.paramed_adj_omics1()
                self.adj_feature_omics2 = self.paramed_adj_omics2()
                self.adj_feature_omics3 = self.paramed_adj_omics3()
                self.adj_feature_omics1_copy = self.EMA_coeffi * self.adj_feature_omics1_copy + (1 - self.EMA_coeffi) * updated[0].detach()
                self.adj_feature_omics2_copy = self.EMA_coeffi * self.adj_feature_omics2_copy + (1 - self.EMA_coeffi) * updated[1].detach()
                self.adj_feature_omics3_copy = self.EMA_coeffi * self.adj_feature_omics3_copy + (1 - self.EMA_coeffi) * updated[2].detach()
            if loss.item() < best:
                best = loss.item()
                stall = 0
                self.best_model_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                stall += 1
            if self.patience and stall >= self.patience:
                self.stopped_epoch = int(epoch)
                break
            if epoch % 20 == 0:
                print(f"Epoch {epoch}: recon={recon.item():.4f} cluster={float(dpcl):.4f} "
                      f"adj={loss_adj.item():.4f} cross={cross.item():.4f} div={float(div):.4f}", flush=True)
        if self.stopped_epoch is None:
            self.stopped_epoch = int(self.epochs - 1)
        self.train_seconds = float(time.time() - start)
        self.fusion_params = int(getattr(self.model, 'fusion_params', 0))
        self.total_params = int(sum(p.numel() for p in self.model.parameters()))
        if torch.cuda.is_available():
            self.peak_gpu_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
        if hasattr(self, 'best_model_state'):
            self.model.load_state_dict(self.best_model_state)
        self.model.eval()
        with torch.no_grad():
            results = self.model(
                self.features_omics1, self.features_omics2, self.features_omics3,
                self.adj_spatial_omics1, self.adj_feature_omics1,
                self.adj_spatial_omics2, self.adj_feature_omics2,
                self.adj_spatial_omics3, self.adj_feature_omics3,
            )
        def norm(x):
            return F.normalize(x, p=2, eps=1e-12, dim=1).detach().cpu().numpy()
        output = {
            'emb_latent_omics1': norm(results['emb_latent_omics1']),
            'emb_latent_omics2': norm(results['emb_latent_omics2']),
            'emb_latent_omics3': norm(results['emb_latent_omics3']),
            'PRAGA': norm(results['emb_latent_combined']),
            'expert_outputs': [t.detach().cpu().numpy() for t in results['expert_outputs']],
            'gate_weights': results['gate_weights'].detach().cpu().numpy(),
            'temperature': float(results['temperature']) if not torch.is_tensor(results['temperature']) else float(results['temperature']),
        }
        return output
