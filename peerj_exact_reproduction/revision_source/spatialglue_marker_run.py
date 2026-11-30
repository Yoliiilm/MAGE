"""SpatialGlue seed2024 with exactly the formal HLN input preprocessing."""
import os,sys,ast,json,hashlib
from pathlib import Path
from types import SimpleNamespace
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import numpy as np
import torch
import main_expert_enhanced as entry
from revision_run import DATASETS
from PRAGA.preprocess import fix_seed,pca
from PRAGA.utils import mclust_R
from revision_metrics import pair_scores
ROOT=Path(__file__).resolve().parent; OUT=ROOT/'completion_20261124'/'SpatialGlue_HLN_s2024'
OUT.mkdir(exist_ok=True)
if (OUT/'COMPLETED.json').exists():sys.exit(0)
args=SimpleNamespace(**DATASETS['HLN'],seed=2024,KNN_k=20,alpha=.9,cl_weight=1.,tau=2.)
tree=ast.parse(Path(entry.__file__).read_text(encoding='utf-8-sig'))
fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
cut=next(i for i,n in enumerate(fn.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='family' for t in n.targets))
fn.body=fn.body[:cut]+[ast.Return(value=ast.Name(id='data',ctx=ast.Load()))]
scope=dict(entry.__dict__);exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),'formal_preprocessing','exec'),scope)
data=scope['main'](args);a=data['adata_omics1'];b=data['adata_omics2']
assert a.obs_names.equals(b.obs_names)
formal=ROOT/'revision_results'/'embeddings'/'HLN_mage_gat_moe_E3_c0.500_d0.000_s2024.npz'
assert np.array_equal(a.obs_names.astype(str),np.load(formal)['spot_ids'])
sys.path.insert(0,str(ROOT.parents[1]/'revision_multiseed_20261105'/'vendor'))
from SpatialGlue.SpatialGlue_pyG import Train_SpatialGlue
fix_seed(2024)
if not torch.cuda.is_available():raise RuntimeError('GPU unavailable')
trainer=Train_SpatialGlue(data,datatype='10x',device=torch.device('cuda:0'),random_seed=2024)
output=trainer.train();emb=output['SpatialGlue']
a.obsm['marker_embedding']=emb;a.obsm['marker_pca']=pca(a,use_reps='marker_embedding',n_comps=20)
mclust_R(a,num_cluster=10,used_obsm='marker_pca',random_seed=2024)
pred=a.obs['mclust'].astype(int).to_numpy();ref=np.loadtxt(args.gt_path,dtype=int)
np.savez_compressed(OUT/'outputs.npz',embedding=emb,prediction=pred,spot_ids=np.asarray(a.obs_names.astype(str),dtype=str))
torch.save(trainer.model.state_dict(),OUT/'model.pt')
meta=dict(status='completed',seed=2024,dataset='HLN',preprocessing='exact formal entry AST before model creation',epochs=trainer.epochs,
 metrics=pair_scores(pred,ref),vendor_sha256=hashlib.sha256(Path(sys.modules['SpatialGlue.SpatialGlue_pyG'].__file__).read_bytes()).hexdigest())
(OUT/'COMPLETED.json').write_text(json.dumps(meta,indent=2))
print('SPATIALGLUE MARKER RUN COMPLETED',meta,flush=True)
