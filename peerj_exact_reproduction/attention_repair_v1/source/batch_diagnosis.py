"""Prespecified MB preprocessing controls; no label-dependent selection."""
import json,os,sys,hashlib,platform,importlib.metadata
from pathlib import Path
import revision_run as runner
BASE=Path(__file__).resolve().parent
OUT=BASE/'batch_diagnosis'
OUT.mkdir(exist_ok=True)
packages=['numpy','scipy','scikit-learn','scanpy','torch','anndata','rpy2']
audit={'python':sys.version,'platform':platform.platform(),'packages':{p:importlib.metadata.version(p) for p in packages},'source_sha256':{str(p.relative_to(BASE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in list((BASE/'PRAGA').glob('*.py'))+[BASE/'main_expert_enhanced.py',BASE/'clustering_utils.py']},'controls':[]}
# The reference is the existing fixed-seed official run; do not rerun unchanged controls.
for fusion,e in [('moe',2),('matched',2)]:
    case=OUT/('MB_'+fusion+'_pca_sign_only')
    runner.JSON_DIR=case/'json';runner.LABEL_DIR=case/'labels';runner.LOG_DIR=case/'logs'
    os.environ['MAGE_DIAGNOSTIC_PCA_SIGN']='1'
    os.environ.pop('MAGE_DIAGNOSTIC_LSI_GLOBAL_RNG',None)
    job=runner.base_job(dataset='MB',num_experts=e,contrastive_weight=.5,diversity_weight=0.,fusion=fusion,seed=2024)
    runner.run_job(job)
    path=runner.json_path(job)
    row={'control':'PCA signs only','fusion':fusion,'seed':2024}
    if path.exists():
        new=json.loads(path.read_text())
        original=json.loads((BASE/'revision_results'/'json'/path.name).read_text())
        target=json.loads((BASE.parents[2]/'MAGE（改）'/'json'/path.name).read_text())
        row.update(original={k:original.get(k) for k in ['ari','nmi','fusion_params','total_params']},diagnostic={k:new.get(k) for k in ['ari','nmi','fusion_params','total_params']},target={k:target.get(k) for k in ['ari','nmi','fusion_params','total_params']})
    else:row['status']='failed; inspect diagnostic log'
    audit['controls'].append(row)
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(row,ensure_ascii=False),flush=True)
print('BATCH DIAGNOSIS FINISHED',flush=True)
