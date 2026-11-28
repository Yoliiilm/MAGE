"""Serial follow-up; avoid concurrent GPU training."""
import os,sys,time,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'completion_20261124'
while True:
 p=OUT/'status.json'
 try:
  if p.exists() and len(json.loads(p.read_text()))>=7:break
 except json.JSONDecodeError:pass
 time.sleep(10)
import revision_run as r
r.JSON_DIR=OUT/'repair'/'json';r.LABEL_DIR=OUT/'repair'/'labels';r.LOG_DIR=OUT/'repair'/'logs'
job=r.base_job(dataset='HLN',num_experts=3,contrastive_weight=.5,diversity_weight=0.,analyze=True)
os.environ['MAGE_INTERPRET_EXPORT']=str(OUT/'interpretation'/r.tag(job))
r.run_job(job,need_analysis=True)
os.environ.pop('MAGE_INTERPRET_EXPORT',None)
with (OUT/'spatialglue.log').open('w',encoding='utf-8') as log:
 result=subprocess.run([sys.executable,'-u',str(ROOT/'spatialglue_marker_run.py')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
(OUT/'followup_status.json').write_text(json.dumps(dict(status='completed' if result.returncode==0 else 'failed',spatialglue_exit=result.returncode),indent=2))
print('FOLLOWUP FINISHED',result.returncode,flush=True)
