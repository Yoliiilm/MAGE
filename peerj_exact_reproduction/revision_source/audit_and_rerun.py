"""Audit recorded settings then repeat the ten prespecified groups, without tuning."""
import json,os,hashlib,sys
from pathlib import Path
import revision_run as runner
BASE=Path(__file__).resolve().parent
PROJECT=BASE.parents[1]
TARGET=PROJECT.parent/'MAGE（改）'
OUT=BASE/'verified_rerun'
OUT.mkdir(exist_ok=True)
groups=[('HLN','gat','mlp',1),('HLN','gat','matched',3),('MB','gat','moe',2),('MB','gat','mlp',1),('MB','gcn','moe',2),('MB','gat','matched',2),('SIM','gat','moe',1),('SIM','gat','mlp',1),('SIM','gcn','moe',1),('SIM','gat','matched',1)]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
audit={'scope':'fixed protocol repeat, not an established correction','checks':[],'setting_mismatches':[],'diagnostic_flags':{},'jobs':100}
for flag in ['MAGE_DIAGNOSTIC_PCA_SIGN','MAGE_DIAGNOSTIC_LSI_GLOBAL_RNG']:
    os.environ.pop(flag,None);audit['diagnostic_flags'][flag]='disabled'
for folder in ['HLN','Mouse_Brain','Simulation']:
    for p in (PROJECT/'Data'/folder).glob('*'):
        if not p.is_file():continue
        old=PROJECT.parent/'MAGE'/'Data'/folder/p.name
        if old.exists():
            identical=sha(p)==sha(old)
            audit['checks'].append({'input':str(p),'matches_original_MAGE':identical})
            if not identical:raise RuntimeError('Input mismatch: '+str(p))
keys=['dataset','family','encoder','fusion','num_experts','contrastive_weight','diversity_weight','seed','patience','n_cells','fusion_params','total_params','optimizer','learning_rate','epochs_max']
for ds,enc,fusion,e in groups:
    for seed in range(2024,2034):
        job=runner.base_job(dataset=ds,encoder=enc,fusion=fusion,num_experts=e,contrastive_weight=.5,diversity_weight=0.,seed=seed)
        name=runner.tag(job)+'.json'
        old=json.loads((TARGET/'json'/name).read_text(encoding='utf-8'))
        new=json.loads((BASE/'revision_results'/'json'/name).read_text(encoding='utf-8'))
        differences={key:[old.get(key),new.get(key)] for key in keys if old.get(key)!=new.get(key)}
        if differences:audit['setting_mismatches'].append({'file':name,'differences':differences})
(OUT/'preflight_audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf-8')
if audit['setting_mismatches']:raise RuntimeError('Recorded settings mismatch; inspect preflight audit before training')
print('PREFLIGHT PASSED; diagnostic flags off; 100 fixed-protocol repeats',flush=True)
runner.JSON_DIR=OUT/'json';runner.LABEL_DIR=OUT/'labels';runner.LOG_DIR=OUT/'logs'
state=[]
for ds,enc,fusion,e in groups:
    for seed in range(2024,2034):
        job=runner.base_job(dataset=ds,encoder=enc,fusion=fusion,num_experts=e,contrastive_weight=.5,diversity_weight=0.,seed=seed)
        runner.run_job(job)
        path=runner.json_path(job)
        status='missing'
        if path.exists():
            record=json.loads(path.read_text(encoding='utf-8'))
            status='completed' if record.get('ari') is not None and record.get('nmi') is not None else 'invalid'
        state.append({'tag':runner.tag(job),'status':status})
        (OUT/'status.json').write_text(json.dumps(state,indent=2),encoding='utf-8')
print('ALL REQUESTED REPEATS FINISHED',flush=True)
