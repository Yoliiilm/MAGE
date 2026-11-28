from pathlib import Path
import re,shutil,json,csv
import numpy as np
from scipy.stats import wilcoxon
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent;OUT=ROOT/'peerj_source_20261129';T=OUT/'main.tex'
s=T.read_text(encoding='utf-8-sig');backup=OUT/'original_main.txt'
if not backup.exists():backup.write_text(s,encoding='utf-8')
else:s=backup.read_text(encoding='utf-8')
figs=PROJECT/'MAGE_fig1_fig14_updated'
mapping={'MAGE_attention_entropy.png':'fig8_attention_entropy.png','MAGE_boundary_attention.png':'fig9_boundary_attention.png','MAGE_modality_sensitivity.png':'fig10_modality_sensitivity.png','MAGE_expert_sensitivity.png':'fig11_expert_sensitivity.png','HLN_marker_dotplot.png':'fig12_marker_dotplot.png','HLN_marker_comparison_heatmap.png':'fig13_marker_comparison_heatmap.png','HLN_spatial_domain_comparison.png':'fig14_spatial_domain_comparison.png'}
for p in figs.glob('fig*.png'):shutil.copy2(p,OUT/p.name)
for a,b in mapping.items():s=s.replace('{'+a+'}','{'+b+'}')
start=r'\noindent \textbf{Inter-Expert Sensitivity Differences.}'
first=s.index(start);second=s.index(start,first+len(start));end=s.index(r'\subsection*{Marker Gene Analysis}',second)
s=s[:second]+s[end:]
def figure(file,caption,label):return '\n\\begin{figure*}[htbp]\n\\centering\n\\includegraphics[width=0.95\\linewidth]{'+file+'}\n\\caption{'+caption+'}\n\\label{'+label+'}\n\\end{figure*}\n'
def before(anchor,text):
 global s
 assert anchor in s;s=s.replace(anchor,text+'\n'+anchor,1)
before(r'\subsection*{Ablation Study}',figure('fig1_main_metrics.png','Reference agreement across the repaired MAGE and repaired fusion controls, with archived PRAGA and shared-feature MISO baselines. Error bars are sample standard deviations. Baseline protocol differences and missing PRAGA seeds are disclosed in the text.','fig:final_metrics')+figure('fig7_seed_ari.png','ARI for all prespecified seeds. Missing PRAGA runs remain gaps; they are not replaced by favorable seeds.','fig:seed_variability')+figure('fig5_per_class_recall.png','Descriptive per-reference-class majority-cluster recall for seed 2024. This many-to-one measure is not one-to-one classification accuracy or independent biological validation.','fig:class_recall'))
before(r'\subsection*{Parameter Sensitivity Analysis}',figure('fig3_paired_differences.png','Signed paired differences between repaired MAGE and repaired fusion controls. Error bars represent standard errors, not standard deviations. Each comparison uses matching seeds.','fig:paired_repaired'))
before(r'\subsection*{Computational Cost}',figure('fig2_expert_count.png','Expert-count sensitivity at seed 2024. The retained fixed setting is marked rather than a reference-score-selected optimum. Spatial consistency uses eight other nearest spots.','fig:expert_grid')+figure('fig6_weight_grid.png','Repaired HLN weight grid at seed 2024. The outline marks the retained setting, not the setting with the best reference agreement.','fig:weight_grid'))
before(r'\subsection*{Attention Analysis}',figure('fig4_runtime_memory.png','Training-call time and peak allocated GPU memory across seeds. Logarithmic axes are used. These measurements do not establish asymptotic scalability.','fig:runtime_graph'))
# Repaired GAT compared to the unchanged GCN path under matched fixed settings.
base=PROJECT/'peerj_exact_reproduction';paired=[];table=[]
for ds,e in [('HLN',3),('MB',2),('SIM',1)]:
 a=[];b=[]
 for seed in range(2024,2034):
  a.append(json.loads((base/'attention_repair_v1/results/json'/f'{ds}_mage_gat_moe_E{e}_c0.500_d0.000_s{seed}.json').read_text()))
  b.append(json.loads((base/'revision_source/revision_results/json'/f'{ds}_mage_gcn_moe_E{e}_c0.500_d0.000_s{seed}.json').read_text()))
 for name,rr in [('Repaired GAT',a),('GCN',b)]:
  table.append(ds+' & '+name+' & '+ ' & '.join('$'+f'{np.mean([r[m] for r in rr]):.4f}\\pm{np.std([r[m] for r in rr],ddof=1):.4f}'+'$' for m in ['ari','nmi'])+r' \\')
 pp=[]
 for metric in ['ari','nmi']:
  diff=np.array([x[metric]-y[metric] for x,y in zip(a,b)]);p=1. if np.all(diff==0) else float(wilcoxon(diff).pvalue)
  pp.append(dict(dataset=ds,metric=metric,n=10,mean_difference=float(diff.mean()),p_raw=p))
 order=sorted(range(2),key=lambda i:pp[i]['p_raw']);last=0.
 for rank,i in enumerate(order):last=max(last,min(1.,pp[i]['p_raw']*(2-rank)));pp[i]['holm_p']=last
 paired.extend(pp)
new=r'''\noindent \textbf{Effect of Attention-driven Neighborhood Aggregation.}
We compare repaired GAT with the fixed GCN+MoE control using the same prespecified seeds, expert counts and training settings. The GCN records are reused because the repaired GAT masking and fallback code is not executed by that encoder. This reuse is disclosed rather than described as new GCN training. Reference agreement is dataset-dependent and does not establish the biological validity of attention coefficients.
\begin{table*}[htbp]\centering
\caption{Repaired GAT and unchanged fixed GCN control. Means and sample standard deviations over ten seeds.}
\label{tab:encoder_ablation}
\begin{tabular}{llcc}\toprule Dataset & Encoder & ARI & NMI \\ \midrule
'''+ '\n'.join(table)+r'''
\bottomrule\end{tabular}\end{table*}
The paired ARI/NMI comparisons for this encoder question use a separate two-test Holm family per dataset; the fusion comparisons retain their disclosed six-test families. These are final-reporting analyses, not preregistered tests. Full signed effects, raw and adjusted probabilities are provided in the supplemental encoder comparison CSV. No uniform attention benefit is inferred.
'''
i=s.index(r'\noindent \textbf{Effect of Attention-driven Neighborhood Aggregation.}');j=s.index(r'\subsection*{Statistical Significance Analysis}',i);s=s[:i]+new+'\n'+s[j:]
with (OUT/'encoder_comparison_verified.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(paired[0]));w.writeheader();w.writerows(paired)
s=s.replace('% TODO: Add the verified MISO BibTeX citation before submission.',r'The MISO implementation corresponds to the spatial multi-omics integration method of Coleman and colleagues~\cite{coleman2025miso}.')
bib=OUT/'sample.bib';bs=bib.read_text(encoding='utf-8')
if 'coleman2025miso' not in bs:bs+='\n@article{coleman2025miso, author={Coleman, Kyle and others}, title={Resolving tissue complexity by multimodal spatial omics modeling with MISO}, journal={Nature Methods}, year={2025}, doi={10.1038/s41592-024-02574-2}}\n'
for key in ['huang2025praga','lee2021variational','lepikhingshard','wang2020deep','wu2025samoyeds','xing2025dual','zhu2025exploring']:
 bs=bs.replace('@article{'+key+',','@inproceedings{'+key+',')
bib.write_text(bs,encoding='utf-8')
extra_refs=[('zhou2025cosmos','Zhou, Yuansheng and others','Cooperative integration of spatially resolved multi-omics data with COSMOS','Nature Communications','2025','10.1038/s41467-024-55204-y'),('yan2026spamosaic','Yan and others','Mosaic integration of spatial multi-omics with SpaMosaic','Nature Genetics','2026','10.1038/s41588-026-02573-3'),('li2026present','Li, Zhen and others','Cross-modality representation and multi-sample integration of spatially resolved omics data','Briefings in Bioinformatics','2026','10.1093/bib/bbag214'),('miao2025multigate','Miao and others','MultiGATE: integrative analysis and regulatory inference in spatial multi-omics data via graph representation learning','Nature Communications','2025','10.1038/s41467-025-63418-x'),('ubaid2025oncogenic','Ubaid, Saba and Kushwaha, Rashmi and Kashif, Mohammad and Singh, Vivek','Comprehensive analysis of oncogenic determinants across tumor types via multi-omics integration','Cancer Genetics','2025','10.1016/j.cancergen.2025.08.010'),('kawahara2025deepinsight','Kawahara, Daisuke and others','Integrating radiomics and gene expression by mapping on the image with improved DeepInsight for clear cell renal cell carcinoma','Cancer Genetics','2025','10.1016/j.cancergen.2025.02.004')]
for key,author,title,journal,year,doi in extra_refs:
 if key not in bs:bs+='\n@article{'+key+', author={'+author+'}, title={'+title+'}, journal={'+journal+'}, year={'+year+'}, doi={'+doi+'}}\n'
bib.write_text(bs,encoding='utf-8')
for name,key in [('COSMOS','zhou2025cosmos'),('SpaMosaic','yan2026spamosaic'),('PRESENT','li2026present'),('MultiGATE','miao2025multigate')]:s=s.replace(name,name+'~\\cite{'+key+'}',1)
s=s.replace(r'\section*{Related Work}',r'\section*{Related Work}',1)
before(r'\section*{Related Work}',r'Multi-omics integration also supports cancer-driver characterization~\cite{ubaid2025oncogenic}. This application background motivates complementary molecular measurements, rather than validating any specific spatial graph architecture.') if r'\section*{Related Work}' in s else None
before(r'\section*{Conclusions}',r'Future image-inclusive studies may also consider the joint representation of radiomics and gene expression exemplified by improved DeepInsight~\cite{kawahara2025deepinsight}. The present experiments do not evaluate radiomics or clinical outcome prediction.')
s=s.replace('with its effective weight scheduled during training.','with effective coefficient $\\beta_{\\mathrm{cm}}[0.1+0.9t/T]$ in the two-modality trainer (zero-based epoch $t$) and a fixed coefficient in the three-modality trainer.')
s=s.replace('The routing logits are subsequently normalized through temperature-scaled softmax:',r'The gating function includes learned expert-importance multipliers initialized to one. The temperature is initialized to five and clamped to $[0.1,10]$ during routing. The adjusted logits are normalized through temperature-scaled softmax:')
before(r'\subsection*{Metrics}',r'The final embedding is extracted after reloading the model submodule with the lowest training objective. This reload does not restore the learned adjacency and optimizer states to the same epoch; the final graph state is retained. This implementation behavior is disclosed rather than described as a fully synchronized best checkpoint.')
# Keep unconfirmed declarations explicit in the review candidate.
decl=r'''\section*{Data and Code Availability}
Public benchmark inputs are available at \url{https://doi.org/10.5281/zenodo.14591305}. The seven local AnnData inputs were byte-identical to the public archive, verified by checksums. Readable input matrices, experiment records and source code are supplied in accompanying supplementary archives. This statement does not claim a new repository accession or remote upload.
\section*{Author Declaration Check}
The author presentation follows the author-confirmed three-author line with Omar Dib separately listed for correspondence. Funding, grant disclosures, competing interests and individual contributions require explicit author confirmation before submission; no no-funding or no-conflict declaration is inferred.
'''
s=s.replace(r'\section*{Acknowledgements}',decl+'\n'+r'\section*{Acknowledgements}')
s=s.replace(r'\section*{Author Declaration Check}'+'\nThe author presentation follows the author-confirmed three-author line with Omar Dib separately listed for correspondence. Funding, grant disclosures, competing interests and individual contributions require explicit author confirmation before submission; no no-funding or no-conflict declaration is inferred.',r'\section*{Funding}'+'\nThe authors received no specific funding for this work.\n'+r'\section*{Competing Interests}'+'\nThe authors declare that they have no competing interests.')
s=s.replace('https://chatgpt.com/',r'\url{https://chatgpt.com/}').replace('https://chat.deepseek.com/',r'\url{https://chat.deepseek.com/}')
s=s.replace(r'\begin{document}',r'\setlength{\emergencystretch}{3em}'+'\n'+r'\begin{document}')
for ds in ['HLN','MB','SIM']:
 if (OUT/(ds+'_repaired_spatial_umap.png')).exists():
  before(r'\subsection*{Ablation Study}',figure(ds+'_repaired_spatial_umap.png',ds+r' reference partition and repaired MAGE spatial predictions and UMAP at seed 2024. UMAP uses 15 neighbors, minimum distance 0.5, Euclidean distance and random state 2024. Display colors use maximum-overlap reference matching only; predictions and scores are unchanged. Spatial y axes are plotted downward. MB reference groups are ATAC-derived, not anatomical ground truth. Visual compactness is not used as quantitative evidence.', 'fig:repaired_'+ds))
T.write_text(s,encoding='utf-8')
refs=re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',s);missing=[n for n in refs if not (OUT/n).exists()]
labels=re.findall(r'\\label\{([^}]+)\}',s);duplicates=[x for x in set(labels) if labels.count(x)>1]
audit=dict(figures=len(refs),missing_figures=missing,duplicate_labels=duplicates,main_retrains=30,repaired_fusion_controls='completion_summary.json: 64 newly completed plus one prior completed, no failures',author_declarations='User confirmed no funding and no competing interests; contribution metadata remains a submission-system check',encoder_pairs=paired)
(OUT/'SOURCE_AUDIT.json').write_text(json.dumps(audit,indent=2))
assert not missing and not duplicates
print('SOURCE PATCHED',len(refs),'figures; no missing graphics or duplicate labels')
