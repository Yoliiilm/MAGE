"""Export pretraining fingerprints without changing training configuration."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
import ast,hashlib,json,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import scipy.sparse as sp
import torch
import main_expert_enhanced as original
import revision_run as runner
BASE=Path(__file__).resolve().parent
OUT=BASE/('input_audit_py'+str(sys.version_info.major)+str(sys.version_info.minor))
audit_seed=int(os.environ.get('MAGE_AUDIT_SEED','2024'))
if 'MAGE_AUDIT_SEED' in os.environ:OUT=OUT.with_name(OUT.name+'_seed'+str(audit_seed))
OUT.mkdir(exist_ok=True)
def fingerprint(x):
    if sp.issparse(x):x=x.toarray()
    x=np.asarray(x)
    return dict(shape=list(x.shape),dtype=str(x.dtype),sha256=hashlib.sha256(x.tobytes()).hexdigest(),mean=float(x.mean()),std=float(x.std()))
source=(BASE/'main_expert_enhanced.py').read_text(encoding='utf-8-sig')
tree=ast.parse(source);fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
body=[]
for node in fn.body:
    if isinstance(node,ast.If) and any(isinstance(c,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='model' for t in c.targets) for c in ast.walk(node)):break
    body.append(node)
fn.body=body+[ast.Return(value=ast.Name(id='data',ctx=ast.Load()))]
namespace=dict(original.__dict__)
exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),'diagnostic_preprocessing','exec'),namespace)
report={'python':sys.version,'torch':torch.__version__,'datasets':{}}
for ds in (['MB'] if os.environ.get('MAGE_AUDIT_MB_ONLY')=='1' else ['MB','SIM']):
    spec=runner.DATASETS[ds]
    config=SimpleNamespace(**{k:v for k,v in spec.items() if k not in ['gt_path','reference_role']},seed=2024,KNN_k=20,alpha=.9,cl_weight=1.,tau=2.,family='mage',encoder='gat',fusion='moe',num_experts=2 if ds=='MB' else 1,contrastive_weight=.5,diversity_weight=0.,temperature_lr_factor=.2,patience=0)
    config.seed=audit_seed
    data=namespace['main'](config)
    result={}
    for key,adata in data.items():
        if not key.startswith('adata_omics'):continue
        result[key]={'spot_ids_sha256':hashlib.sha256('\n'.join(adata.obs_names).encode()).hexdigest(),'features':fingerprint(adata.obsm['feat'])}
        np.save(OUT/f'{ds}_{key}_features.npy',adata.obsm['feat'])
        if 'adj_feature' in adata.obsm:result[key]['adj_feature']=fingerprint(adata.obsm['adj_feature'])
    report['datasets'][ds]=result
    (OUT/'fingerprints.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(ds,json.dumps(result),flush=True)
print('INPUT AUDIT COMPLETED',flush=True)
