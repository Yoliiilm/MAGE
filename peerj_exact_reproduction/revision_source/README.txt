返修实验实际入口
==================

不要用仓库里的 run.sh 复现这轮返修。run.sh 仍走发布时的设置：模拟数据调用
PRAGA 的 Train_3M（SGD，没有 MoE），早停 patience 默认为 20，专家数固定为 2。
返修日志里的 AdamW 三模态 MAGE 来自下面这套脚本。

批量实验只从 MAGE 目录启动：

    conda activate ST
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
    export MPLBACKEND=Agg
    export R_HOME="$CONDA_PREFIX/lib/R"
    cd /path/to/MAGE
    python -u revision_run.py --phase all

--phase all 先在 HLN 上用空间纯度选权重，再为每个数据集选专家数，然后跑 10 个种子。
已有 selection.json 时，只补正式比较用：

    python -u revision_run.py --phase eval

只重算均值和 Wilcoxon：

    python -u revision_run.py --phase summarize

种子是 2024 到 2033。revision_run.py 把 patience 固定写成 0，即跑满预定轮数
（HLN 30，MB 300，模拟数据 200）。这是 MB 和早停结果对不上的一个原因。


五种配置分别从哪个文件启动
--------------------------

revision_run.py 的 run_eval() 决定配置，run_job() 决定脚本。

family=praga 时启动 main.py，其余全部启动 main_expert_enhanced.py。
切换不靠改源码，只靠命令行：

    --encoder   gat 或 gcn
    --fusion    moe、mlp 或 matched
    --family    mage 或 praga
    --num_experts

本轮被选中的权重是 contrastive_weight=0.5，diversity_weight=0.0。
专家数按数据集不同：HLN 为 3，MB 为 2，模拟数据为 1。

1. MAGE（GAT + MoE）
   文件：main_expert_enhanced.py
   HLN/MB 进入 TrainEnhanced（PRAGA/Train_model_enhanced.py），优化器 AdamW。
   参数：--family mage --encoder gat --fusion moe
         HLN 再加 --num_experts 3；MB 加 --num_experts 2；模拟数据加 --num_experts 1

2. w/o MoE
   仍是 main_expert_enhanced.py，不是 main.py，也不是 PRAGA。
   编码器和对比损失保持不变，融合换成 PRAGA 的两层 MLP。
   实现：PRAGA/model_expert_enhanced.py 里的 PlainFusion，由 build_fusion('mlp') 构造。
   参数：--family mage --encoder gat --fusion mlp --num_experts 1
   权重仍是 0.5 和 0.0。

3. GCN + MoE
   同一个 main_expert_enhanced.py。
   encoder=gcn 时 use_attention=False，EnhancedEncoder 走 GCN。融合仍是 MoE。
   参数：--family mage --encoder gcn --fusion moe
   专家数与该数据集的 MAGE 相同（HLN 3，MB 2，模拟 1）。

4. 等参数单网络
   同一个 main_expert_enhanced.py。
   fusion=matched 时 build_fusion 先数 MoE 的参数量，再把 WideFusion 加宽到不少于这个数。
   参数：--family mage --encoder gat --fusion matched
   专家数同样跟该数据集的 MAGE 走。它不是 w/o MoE；w/o MoE 是小的两层 MLP。

5. PRAGA 基线
   文件：main.py
   双模态用 PRAGA/Train_model.py，优化器被设为 SGD。
   模拟数据用 PRAGA/Train_model_3M.py，也是 SGD。
   参数：--family praga --encoder gcn --fusion mlp --num_experts 0
         --contrastive_weight 0 --diversity_weight 0


人工合成数据为什么会走到 SGD
----------------------------

main_expert_enhanced.py 里有两个模拟数据分支，大约在定义模型的位置：

    if data_type == Simulation 且 family == mage:
        使用 PRAGA/mage3.py 的 Train3MAGE
        优化器 AdamW，编码器 GAT/GCN，融合由 --fusion 决定
    elif data_type == Simulation:
        使用 PRAGA/Train_model_3M.py 的 Train_3M
        优化器 SGD，没有 MoE

只把数据设成 Simulation、但不传 --family mage，就会进入第二个分支。
run.sh 和发布入口走的就是这个分支。返修日志里的三模态 MAGE 必须带 --family mage。
Train3MAGE 在 PRAGA/mage3.py：self.optimizer_name = 'AdamW'，
后面创建的是 torch.optim.AdamW。


单条命令示例
------------

路径末尾要有斜杠。main_expert_enhanced.py 直接拼接文件名，main.py 自己会再加一层斜杠。
下面以 HLN、种子 2024 为例。MB 把 data_type 换成 Spatial-epigenome-transcriptome，
目录换成 ./Data/Mouse_Brain/，n_clusters 和 init_k 换成 14，RNA_weight 1，ADT_weight 10，
专家数换成 2。模拟数据把 data_type 换成 Simulation，目录 ./Data/Simulation/，
n_clusters 和 init_k 换成 5，并确认 --family mage。

MAGE：

    python main_expert_enhanced.py \
      --file_fold ./Data/HLN/ --data_type 10x \
      --n_clusters 10 --init_k 10 --KNN_k 20 --alpha 0.9 --cl_weight 1 \
      --RNA_weight 5 --ADT_weight 5 --tau 2 \
      --seed 2024 --encoder gat --fusion moe --family mage --num_experts 3 \
      --contrastive_weight 0.5 --diversity_weight 0 --temperature_lr_factor 0.2 \
      --patience 0 --skip_vis

w/o MoE：把上面命令改成 --encoder gat --fusion mlp --num_experts 1

GCN+MoE：改成 --encoder gcn --fusion moe --num_experts 3

等参数 MLP：改成 --encoder gat --fusion matched --num_experts 3

PRAGA：

    python main.py \
      --file_fold ./Data/HLN/ --data_type 10x \
      --n_clusters 10 --init_k 10 --KNN_k 20 --alpha 0.9 --cl_weight 1 \
      --RNA_weight 5 --ADT_weight 5 --tau 2 \
      --seed 2024 --encoder gcn --fusion mlp --family praga --num_experts 0 \
      --contrastive_weight 0 --diversity_weight 0 --patience 0 --skip_vis


覆盖到已有代码时需要替换的文件
------------------------------

这些文件覆盖原仓库中的同名文件即可。数据目录和 revision_results 里的 json、
标签、日志不必一起传。

    revision_run.py                 批量调度
    main_expert_enhanced.py         MAGE 入口，含模拟数据分支
    main.py                         PRAGA 入口
    revision_metrics.py             指标、注意力和模态扰动
    clustering_utils.py             聚类更新
    PRAGA/mage3.py                  三模态 MAGE，AdamW
    PRAGA/model_expert_enhanced.py  MoE、PlainFusion、WideFusion、GAT/GCN
    PRAGA/Train_model_enhanced.py   双模态 MAGE 训练，AdamW
    PRAGA/Train_model.py            双模态 PRAGA
    PRAGA/Train_model_3M.py         三模态 PRAGA，SGD
    PRAGA/utils.py                  mclust 调用

作图脚本 revision_results/make_figures.py 不参与训练。PROTOCOL.txt 是选参规则的原文。


和已有 HLN、MB 结果对齐时注意
----------------------------

MB 的参考文件 MB_cluster.txt 等于过滤后的 ATAC_clusters，不是手工解剖分区。
过滤是 filter_genes(min_cells=10) 再 filter_cells(min_genes=200)，剩下 9196 个点。
RNA_clusters 单独计分。

多样性损失权重选成 0。EnhancedDiversityLoss 里专家对比项的系数仍写死为 0.1，
所以日志里 diversity 不是 0，不代表命令行的 diversity_weight 不是 0。

MB 上 GAT+MoE 的 10 种子 ARI 标准差大约 0.08。只对一个种子，和均值差一截是预期现象。
PRAGA 在 MB 上有 3 个种子训练发散，没有进入均值。
