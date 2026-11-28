"""Repeat a fixed simulation control without selecting seeds or overwriting runs."""
import json,os
from pathlib import Path
import revision_run as runner
case='diagnostic_lsi_global_rng_2024' if os.environ.get('MAGE_DIAGNOSTIC_LSI_GLOBAL_RNG')=='1' else 'diagnostic_repeat_2024_verified'
OUT=Path(__file__).resolve().parent/case
if os.environ.get('MAGE_DIAGNOSTIC_PCA_SIGN')=='1':OUT=OUT.with_name('diagnostic_lsi_and_pca_sign_2024')
if OUT.exists():raise RuntimeError('Diagnostic output already exists')
OUT.mkdir()
runner.JSON_DIR=OUT/'json';runner.LABEL_DIR=OUT/'labels';runner.LOG_DIR=OUT/'logs'
job=runner.base_job(dataset='SIM',num_experts=1,contrastive_weight=.5,diversity_weight=0.,fusion='matched',seed=2024)
runner.run_job(job)
path=runner.json_path(job)
if path.exists():
    new=json.loads(path.read_text())
    old=json.loads((Path(__file__).parent/'revision_results'/'json'/path.name).read_text())
    print('SELF REPRODUCTION',flush=True)
    for key in ['ari','nmi','fusion_params','total_params']:
        print(key,'previous=',old.get(key),'repeat=',new.get(key),flush=True)
else:raise RuntimeError('No diagnostic record; inspect log')
