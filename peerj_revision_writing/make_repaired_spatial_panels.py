import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from umap import UMAP
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score,normalized_mutual_info_score
from sklearn.metrics.cluster import contingency_matrix
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent;OUT=ROOT/'peerj_source_20261129';BASE=PROJECT/'peerj_exact_reproduction/attention_repair_v1/results'
palette=['#0072FF','#FF7900','#00A344','#ED1024','#A600FF','#9E4510','#F000A0','#B0AD00','#00BED0','#0049A8','#FFB000','#00CE52','#FF4040','#7200CC']
manifest=[]
for ds,e,folder,gt in [('HLN',3,'HLN','GT_labels.txt'),('MB',2,'Mouse_Brain','MB_cluster.txt'),('SIM',1,'Simulation','GT.txt')]:
 stem=f'{ds}_mage_gat_moe_E{e}_c0.500_d0.000_s2024';r=json.loads((BASE/'json'/(stem+'.json')).read_text());p=BASE/'labels'/(stem+'.txt');predraw=np.loadtxt(p,dtype=int);refraw=np.loadtxt(PROJECT/'Data'/folder/gt,dtype=int)
 assert abs(adjusted_rand_score(refraw,predraw)-r['ari'])<1e-10
 assert abs(normalized_mutual_info_score(refraw,predraw)-r['nmi'])<1e-10
 data=np.load(BASE/'embeddings'/(stem+'.npz'));xy=data['spatial'];ids=data['spot_ids'];emb=data['embedding']
 ix=np.array([int(str(i)[:4]) for i in ids]) if ds=='SIM' else np.arange(len(ids));pred=predraw[ix];ref=refraw[ix]
 cache=OUT/(ds+'_repaired_umap.npy')
 if cache.exists():umap=np.load(cache)
 else:umap=UMAP(n_neighbors=15,min_dist=.5,metric='euclidean',random_state=2024,n_jobs=1).fit_transform(emb);np.save(cache,umap)
 u,v=np.unique(ref),np.unique(pred);a,b=linear_sum_assignment(-contingency_matrix(ref,pred));mapping={int(v[j]):int(i) for i,j in zip(a,b)}
 col=[palette[mapping.get(int(i),0)] for i in pred];refcol=[palette[np.where(u==i)[0][0]] for i in ref]
 fig,axs=plt.subplots(1,3,figsize=(12,4.5),layout='constrained')
 for ax,points,colors,title in zip(axs,[xy,xy,umap],[refcol,col,col],['ATAC-derived reference' if ds=='MB' else 'Reference partition','Repaired MAGE | spatial','Repaired MAGE | UMAP']):
  ax.scatter(points[:,0],points[:,1],c=colors,s=16 if ds!='MB' else 5,linewidths=0,alpha=1);ax.set_title(title);ax.set_xticks([]);ax.set_yticks([])
 for ax in axs[:2]:ax.set_aspect('equal');ax.invert_yaxis()
 fig.suptitle(ds+' | seed 2024 | display color matching only')
 for ext in ['png','pdf']:fig.savefig(OUT/(ds+'_repaired_spatial_umap.'+ext),dpi=300,bbox_inches='tight')
 plt.close(fig);manifest.append(dict(dataset=ds,seed=2024,ari=r['ari'],nmi=r['nmi'],labels_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),prediction_verified=True,umap='15 neighbors, min_dist=.5, Euclidean, random_state=2024; display only'))
(OUT/'SPATIAL_FIGURE_PROVENANCE.json').write_text(json.dumps(manifest,indent=2));print('REPAIRED SPATIAL PANELS VERIFIED')
