from pathlib import Path
import json,csv
import numpy as np
ROOT=Path(__file__).resolve().parent
def summarize():
 rows=[];means=[]
 for ds,e in [('HLN',3),('MB',2),('SIM',1)]:
  rr=[]
  for seed in range(2024,2034):
   name=f'{ds}_mage_gat_moe_E{e}_c0.500_d0.000_s{seed}.json'
   new=json.loads((ROOT/'results/json'/name).read_text());old=json.loads((ROOT.parent/'revision_source/revision_results/json'/name).read_text())
   row=dict(dataset=ds,seed=seed,old_ari=old['ari'],new_ari=new['ari'],delta_ari=new['ari']-old['ari'],old_nmi=old['nmi'],new_nmi=new['nmi'],delta_nmi=new['nmi']-old['nmi']);rows.append(row);rr.append(row)
  means.append(dict(dataset=ds,n=10,**{key:float(np.mean([r[key] for r in rr])) for key in ['old_ari','new_ari','delta_ari','old_nmi','new_nmi','delta_nmi']},ari_sd=float(np.std([r['new_ari'] for r in rr],ddof=1)),nmi_sd=float(np.std([r['new_nmi'] for r in rr],ddof=1))))
 for name,data in [('main_paired_old_new.csv',rows),('main_mean_sd.csv',means)]:
  with (ROOT/name).open('w',newline='',encoding='utf-8-sig') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
 (ROOT/'MAIN_30_COMPLETED.json').write_text(json.dumps(dict(status='completed',main_runs=30,controls_not_queued=True),indent=2))
