import json,hashlib,urllib.request,zipfile,time
from pathlib import Path
import h5py,numpy as np
BASE=Path(__file__).resolve().parent;PROJECT=BASE.parents[1]
j=json.loads((BASE/'zenodo_record.json').read_text());file=j['files'][0];archive=BASE/'Data_zenodo14591305.zip'
if not archive.exists():
 start=time.time();done=0;last=0
 with urllib.request.urlopen(file['links']['self'],timeout=60) as src,archive.with_suffix('.partial').open('wb') as dst:
  while True:
   chunk=src.read(4*1024*1024)
   if not chunk:break
   dst.write(chunk);done+=len(chunk)
   if time.time()-last>10:print('DOWNLOAD',done,'/',file['size'],flush=True);last=time.time()
 archive.with_suffix('.partial').rename(archive)
def digest_file(p,algorithm='sha256'):
 h=hashlib.new(algorithm)
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
 return h.hexdigest()
assert digest_file(archive,'md5')==file['checksum'].split(':')[1],'Archive checksum mismatch'
report=dict(public_record='https://zenodo.org/records/14591305',record_version=j.get('metadata',{}).get('version'),archive_checksum=file['checksum'],archive_verified=True,inputs=[])
with zipfile.ZipFile(archive) as z:
 for folder in ['HLN','Mouse_Brain','Simulation']:
  for p in (PROJECT/'Data'/folder).glob('*.h5ad'):
   candidates=[n for n in z.namelist() if ('/'+n.replace('\\','/')).endswith('/'+folder+'/'+p.name)]
   if len(candidates)!=1:raise ValueError('Ambiguous archive entry '+str(p)+' '+str(candidates))
   h=hashlib.sha256()
   with z.open(candidates[0]) as f:
    for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
   local=digest_file(p);match=local==h.hexdigest()
   row=dict(path=str(p.relative_to(PROJECT)),archive_entry=candidates[0],local_sha256=local,archive_sha256=h.hexdigest(),byte_identical=match)
   with h5py.File(p,'r') as f:
    x=f['X'];arr=x['data'][:] if isinstance(x,h5py.Group) else x[:].ravel()
    row.update(nonzero_min=float(arr.min()),nonzero_max=float(arr.max()),negative_values=int((arr<0).sum()),noninteger_values=int((np.abs(arr-np.rint(arr))>1e-6).sum()),stored_values=int(arr.size),layers=list(f['layers']),uns=list(f['uns']))
   report['inputs'].append(row);print('VERIFIED',p.name,folder,match,flush=True)
report['marker_conclusion']='HLN RNA stored entries are nonnegative integers and match the public archive if byte_identical=true. Treat X as the public supplied count matrix, without claiming access to original instrument-level data or unrecorded upstream processing.'
(BASE/'public_input_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print('PUBLIC INPUT AUDIT COMPLETED',flush=True)
