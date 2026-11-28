"""Resume-safe isolated completion queue with per-job evidence and notifications."""
import os,json,datetime,urllib.request,urllib.parse
from pathlib import Path
import revision_run as r
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'completion_20261124'
OUT.mkdir(exist_ok=True)
r.JSON_DIR=OUT/'json';r.LABEL_DIR=OUT/'labels';r.LOG_DIR=OUT/'logs'
for key in list(os.environ):
    if key.startswith('MAGE_DIAGNOSTIC_'): os.environ.pop(key)
jobs=[r.base_job(dataset=d,num_experts=e,contrastive_weight=.5,diversity_weight=0.,analyze=True) for d,e in [('HLN',3),('MB',2),('SIM',1)]]
formal=ROOT/'revision_results'/'json'
for p in sorted(formal.glob('*.json')):
    record=json.loads(p.read_text())
    if record.get('family')=='praga' and ('ari' not in record or record.get('ari') is None):
        jobs.append(r.base_job(**{k:record[k] for k in ['dataset','family','encoder','fusion','num_experts','contrastive_weight','diversity_weight','seed']}))
state=[]
for job in jobs:
    name=r.tag(job)
    os.environ['MAGE_INTERPRET_EXPORT']=str(OUT/'interpretation'/name)
    r.run_job(job,need_analysis=job.get('analyze',False))
    p=r.json_path(job); new=json.loads(p.read_text()) if p.exists() else {}
    status='completed' if new.get('ari') is not None else 'failed'
    comparison={}
    if status=='completed' and (formal/p.name).exists():
        old=json.loads((formal/p.name).read_text())
        comparison={key: None if old.get(key) is None else new[key]-old[key] for key in ['ari','nmi']}
    state.append(dict(tag=name,status=status,formal_metric_difference=comparison,time=datetime.datetime.now().isoformat()))
    (OUT/'status.json').write_text(json.dumps(state,indent=2))
    print('FINISHED',state[-1],flush=True)
    # Existing user-authorized endpoint is read from the established notifier.
    try:
        import re
        source=(ROOT.parent/'watch_pca_diagnostic.py').read_text(encoding='utf-8')
        match=re.search(r'https://api.day.app/REPLACE_WITH_YOUR_KEY',source)
        endpoint=os.environ.get('MAGE_BARK_ENDPOINT') or (match.group(0) if match else None)
        if endpoint:
            url=endpoint.rstrip('/')+'/'+urllib.parse.quote('MAGE返修补全')+'/'+urllib.parse.quote(name+' '+status)
            urllib.request.urlopen(url,timeout=10).close()
    except Exception as exc: print('NOTIFY_FAILED',type(exc).__name__,flush=True)
print('COMPLETION QUEUE FINISHED',flush=True)
