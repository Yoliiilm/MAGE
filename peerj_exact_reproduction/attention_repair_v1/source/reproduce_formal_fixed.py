"""Portable fixed-protocol reproduction; separate output and no label-based tuning."""
import os
from pathlib import Path
import revision_run as runner
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'reproduction_fixed'
runner.JSON_DIR=OUT/'json';runner.LABEL_DIR=OUT/'labels';runner.LOG_DIR=OUT/'logs'
for key in list(os.environ):
 if key.startswith('MAGE_DIAGNOSTIC_'):os.environ.pop(key)
for dataset,e in [('HLN',3),('MB',2),('SIM',1)]:
 for seed in range(2024,2034):
  for encoder,fusion,experts,family,c in [('gat','moe',e,'mage',.5),('gat','mlp',1,'mage',.5),('gcn','moe',e,'mage',.5),('gat','matched',e,'mage',.5),('gcn','mlp',0,'praga',0.)]:
   analyze=seed==2024 and family=='mage' and encoder=='gat' and fusion=='moe'
   job=runner.base_job(dataset=dataset,seed=seed,encoder=encoder,fusion=fusion,num_experts=experts,family=family,contrastive_weight=c,diversity_weight=0.,analyze=analyze)
   if analyze:os.environ['MAGE_INTERPRET_EXPORT']=str(OUT/'interpretation'/runner.tag(job))
   else:os.environ.pop('MAGE_INTERPRET_EXPORT',None)
   runner.run_job(job,need_analysis=analyze)
print('FIXED PROTOCOL ATTEMPTS FINISHED; inspect individual failures',flush=True)
