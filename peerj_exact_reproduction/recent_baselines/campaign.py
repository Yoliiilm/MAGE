import os,sys,json,subprocess,datetime,urllib.parse,urllib.request
from pathlib import Path
BASE=Path(__file__).resolve().parent;state=[]
protocol=dict(method='MISO',datasets=['HLN','MB','SIM'],seeds=list(range(2024,2034)),
 input='Shared formal per-seed modality PCA/LSI features and exact retained spot order; this replaces the native raw-count preprocessing, with no tissue image input.',
 model='Unmodified official kpcoleman/miso commit '+(BASE/'vendor/miso/COMMIT.txt').read_text(encoding='utf-8-sig').strip(),
 settings='All views, all pairwise interactions, official sparse=True with neighbors=100 for every dataset, 1000 epochs/modality, native KMeans with fixed random_state=100.',
 selection='No reference-based hyperparameter selection; do not replace formal MAGE settings.',
 scope='Shared-feature baseline, not an exact reproduction of the publication environment or a separate hyperparameter search.')
(BASE/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
for ds in protocol['datasets']:
 for seed in protocol['seeds']:
  folder=BASE/'runs'/ds/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=True)
  print('START MISO',ds,seed,flush=True)
  with (folder/'run.log').open('w',encoding='utf-8') as log:
   done=subprocess.run([sys.executable,'-u',str(BASE/'run_miso.py'),'--dataset',ds,'--seed',str(seed)],cwd=BASE,stdout=log,stderr=subprocess.STDOUT)
  record=folder/'COMPLETED.json';status='completed' if done.returncode==0 and record.exists() else 'failed'
  row=dict(dataset=ds,seed=seed,status=status,exit_code=done.returncode,time=datetime.datetime.now().isoformat());state.append(row)
  (BASE/'status.json').write_text(json.dumps(state,indent=2),encoding='utf-8');print('END',row,flush=True)
  endpoint=os.environ.get('MAGE_BARK_ENDPOINT')
  if endpoint:
   try:
    title='MISO新增基线 '+ds+' seed '+str(seed)
    body=status+((' ARI/NMI '+str(json.loads(record.read_text())['metrics']['ari'])+'/'+str(json.loads(record.read_text())['metrics']['nmi'])) if status=='completed' else ' 请检查日志')
    urllib.request.urlopen(endpoint.rstrip('/')+'/'+urllib.parse.quote(title)+'/'+urllib.parse.quote(body),timeout=15).close()
   except Exception as e:print('NOTIFY_FAILED',type(e).__name__,flush=True)
  if status=='failed':raise RuntimeError('Fix run failure before continuing; do not silently skip')
(BASE/'CAMPAIGN_COMPLETED.json').write_text(json.dumps(dict(status='completed',valid=len(state)),indent=2))
print('ALL 30 MISO RUNS COMPLETED',flush=True)
