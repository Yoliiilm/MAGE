from pathlib import Path
import json,csv
import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import adjusted_rand_score,normalized_mutual_info_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE=Path(__file__).resolve().parent;FORMAL=BASE.parent/'revision_source'/'revision_results'/'json';OUT=BASE/'summary';OUT.mkdir(exist_ok=True)
rows=[];summary=[];tests=[]
for ds,e in [('HLN',3),('MB',2),('SIM',1)]:
 for seed in range(2024,2034):
  p=BASE/'runs'/ds/f'seed_{seed}'/'COMPLETED.json'
  if not p.exists():raise RuntimeError('Incomplete campaign: '+str(p))
  r=json.loads(p.read_text());m=json.loads((FORMAL/f'{ds}_mage_gat_moe_E{e}_c0.500_d0.000_s{seed}.json').read_text())
  bundle=np.load(p.parent/'outputs.npz');ids=bundle['spot_ids'];pred=bundle['prediction']
  formal_ids=np.load(FORMAL.parent/'embeddings'/f'{ds}_mage_gat_moe_E{e}_c0.500_d0.000_s{seed}.npz')['spot_ids']
  assert np.array_equal(ids,formal_ids)
  folder,filename={'HLN':('HLN','GT_labels.txt'),'MB':('Mouse_Brain','MB_cluster.txt'),'SIM':('Simulation','GT.txt')}[ds]
  ref=np.loadtxt(BASE.parents[1]/'Data'/folder/filename,dtype=int)
  if ds=='SIM':ref=ref[[int(str(i)[:4]) for i in ids]]
  assert abs(adjusted_rand_score(ref,pred)-r['metrics']['ari'])<1e-12
  assert abs(normalized_mutual_info_score(ref,pred)-r['metrics']['nmi'])<1e-12
  with (p.parent/'predictions.tsv').open('w',encoding='utf-8',newline='') as f:
   w=csv.writer(f,delimiter='\t');w.writerow(['spot_id','prediction','reference']);w.writerows(zip(ids,pred,ref))
  rows.append(dict(dataset=ds,seed=seed,mage_ari=m['ari'],mage_nmi=m['nmi'],miso_ari=r['metrics']['ari'],miso_nmi=r['metrics']['nmi'],fit_seconds=r['fit_seconds'],peak_gpu_mb=r['peak_gpu_mb']))
 rr=[r for r in rows if r['dataset']==ds]
 for metric in ['ari','nmi']:
  for method in ['mage','miso']:
   x=np.array([r[method+'_'+metric] for r in rr]);summary.append(dict(dataset=ds,method=method,metric=metric,n=len(x),mean=x.mean(),sample_sd=x.std(ddof=1)))
  delta=np.array([r['mage_'+metric]-r['miso_'+metric] for r in rr]);pvalue=1. if np.all(delta==0) else float(wilcoxon(delta,alternative='two-sided').pvalue)
  tests.append(dict(dataset=ds,metric=metric,n_pairs=len(delta),mean_difference_mage_minus_miso=delta.mean(),p_raw=pvalue,holm_p=None,family='2 supplemental MISO comparisons per dataset; native clustering protocols differ'))
 family=tests[-2:];ordered=sorted(range(2),key=lambda i:family[i]['p_raw']);last=0.
 for rank,i in enumerate(ordered):last=max(last,min(1.,family[i]['p_raw']*(2-rank)));family[i]['holm_p']=last
for filename,data in [('per_seed.csv',rows),('mean_sd.csv',summary),('paired_tests.csv',tests)]:
 with (OUT/filename).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
plt.rcParams.update({'font.size':14})
fig,axs=plt.subplots(1,3,figsize=(12,3.6))
fig.subplots_adjust(top=.78,bottom=.18,left=.055,right=.99,wspace=.27)
for ax,ds in zip(axs,['HLN','MB','SIM']):
 for j,method in enumerate(['mage','miso']):
  rr=[next(r for r in summary if r['dataset']==ds and r['method']==method and r['metric']==metric) for metric in ['ari','nmi']]
  ax.bar(np.arange(2)+(j-.5)*.34,[r['mean'] for r in rr],.34,yerr=[r['sample_sd'] for r in rr],capsize=3,color=['#0072FF','#ED1024'][j],label=['MAGE','MISO shared features'][j])
 ax.set_xticks([0,1],['ARI','NMI']);ax.set_ylim(0,1);ax.set_title(ds+' | 10 paired seeds')
handles,labels=axs[0].get_legend_handles_labels()
fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,1.),ncol=2,frameon=False)
for ext in ['png','svg']:fig.savefig(BASE.parent/'final_figures'/('Fig_MISO_recent_baseline.'+ext),dpi=240,bbox_inches='tight')
(OUT/'COMPLETED.json').write_text(json.dumps(dict(status='completed',n=30,n_pairs_per_dataset=10,comparison='Supplementary fixed shared-feature MISO with native KMeans versus formal MAGE with mclust; not isolated architecture comparison'),indent=2))
print('ALL MISO SUMMARY AND PAIRED TESTS VERIFIED',flush=True)
