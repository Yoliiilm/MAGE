"""Ten prespecified paired PCA-sign controls using seed-specific references."""
import os,sys,json,subprocess
from pathlib import Path
import revision_run as runner
BASE=Path(__file__).resolve().parent
OUT=BASE/'mb_matched_pca_10seeds'
OUT.mkdir(exist_ok=True)
runner.JSON_DIR=OUT/'json';runner.LABEL_DIR=OUT/'labels';runner.LOG_DIR=OUT/'logs'
records=[]
for seed in range(2024,2034):
    env=os.environ.copy()
    env['MAGE_AUDIT_SEED']=str(seed);env['MAGE_AUDIT_MB_ONLY']='1'
    for key in ['MAGE_DIAGNOSTIC_PCA_SIGN','MAGE_DIAGNOSTIC_LSI_GLOBAL_RNG','MAGE_DIAGNOSTIC_PCA_REFERENCE']:env.pop(key,None)
    reference=BASE/f'input_audit_py313_seed{seed}'
    print('REFERENCE PREPROCESSING',seed,flush=True)
    with (OUT/f'reference_seed_{seed}.log').open('w',encoding='utf-8') as log:
        subprocess.run([r'C:\Users\lagom\Miniconda3\python.exe','-u',str(BASE/'diagnose_inputs.py')],env=env,cwd=BASE,stdout=log,stderr=subprocess.STDOUT,check=True)
    if not (reference/'MB_adata_omics1_features.npy').exists():raise RuntimeError('Missing seed-specific reference')
    os.environ['MAGE_DIAGNOSTIC_PCA_SIGN']='1'
    os.environ['MAGE_DIAGNOSTIC_PCA_REFERENCE']=str(reference)
    os.environ.pop('MAGE_DIAGNOSTIC_LSI_GLOBAL_RNG',None)
    job=runner.base_job(dataset='MB',encoder='gat',fusion='matched',num_experts=2,contrastive_weight=.5,diversity_weight=0.,seed=seed)
    print('TRAINING SIGN CONTROL',seed,flush=True)
    runner.run_job(job)
    p=runner.json_path(job)
    row={'seed':seed,'status':'failed'}
    if p.exists():
        n=json.loads(p.read_text());o=json.loads((BASE/'revision_results'/'json'/p.name).read_text());t=json.loads((BASE.parents[2]/'MAGE（改）'/'json'/p.name).read_text())
        row.update(status='completed' if n.get('ari') is not None else 'invalid',diagnostic={k:n.get(k) for k in ['ari','nmi']},original={k:o.get(k) for k in ['ari','nmi']},target={k:t.get(k) for k in ['ari','nmi']})
    records.append(row)
    (OUT/'paired_diagnostic_results.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    print(json.dumps(row),flush=True)
print('TEN SEED PCA DIAGNOSIS FINISHED',flush=True)
