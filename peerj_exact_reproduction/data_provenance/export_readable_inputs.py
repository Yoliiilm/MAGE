"""Lossless readable public-input matrices; does not imply instrument-level raw data."""
from pathlib import Path
import json,gzip,hashlib,csv
import h5py,numpy as np
BASE=Path(__file__).resolve().parent;PROJECT=BASE.parents[1];OUT=BASE/'readable_inputs';OUT.mkdir(exist_ok=True)
def decode(x):return x.decode() if isinstance(x,bytes) else str(x)
manifest=[]
for folder in ['HLN','Mouse_Brain','Simulation']:
 for p in (PROJECT/'Data'/folder).glob('*.h5ad'):
  target=OUT/folder/p.stem;target.mkdir(parents=True,exist_ok=True)
  if (target/'COMPLETED.json').exists():manifest.append(json.loads((target/'COMPLETED.json').read_text()));continue
  print('EXPORT',folder,p.name,flush=True)
  with h5py.File(p,'r') as f:
   x=f['X'];encoding=decode(x.attrs['encoding-type'])
   if encoding=='array':
    from scipy import sparse
    dense_csr=sparse.csr_matrix(x[:]);values=dense_csr.data;indices=dense_csr.indices;indptr=dense_csr.indptr;shape=dense_csr.shape;encoding='csr_matrix'
   elif encoding in ['csr_matrix','csc_matrix']:
    values=x['data'][:];indices=x['indices'][:];indptr=x['indptr'][:];shape=tuple(int(i) for i in x.attrs['shape'])
   else:raise ValueError('Unexpected X storage '+encoding)
   integral=bool(np.all(np.abs(values-np.rint(values))<=1e-6));field='integer' if integral else 'real'
   obs=f['obs'];var=f['var'];ids=[decode(i) for i in obs[obs.attrs['_index']][:]];genes=[decode(i) for i in var[var.attrs['_index']][:]]
   with (target/'spots.tsv').open('w',encoding='utf-8',newline='') as handle:
    w=csv.writer(handle,delimiter='\t');w.writerow(['matrix_row_1based','spot_id']);w.writerows(enumerate(ids,1))
   with (target/'features.tsv').open('w',encoding='utf-8',newline='') as handle:
    w=csv.writer(handle,delimiter='\t');w.writerow(['matrix_column_1based','feature_id']);w.writerows(enumerate(genes,1))
   with gzip.open(target/'matrix.mtx.gz','wt',encoding='ascii',compresslevel=3) as handle:
    handle.write(f'%%MatrixMarket matrix coordinate {field} general\n% Rows are spots; columns are features; values are public supplied X without normalization\n{shape[0]} {shape[1]} {len(values)}\n')
    for block in range(len(indptr)-1):
     lo,hi=int(indptr[block]),int(indptr[block+1]);other=indices[lo:hi]+1
     row=np.full(hi-lo,block+1) if encoding=='csr_matrix' else other
     col=other if encoding=='csr_matrix' else np.full(hi-lo,block+1)
     data=np.column_stack([row,col,values[lo:hi]])
     np.savetxt(handle,data,fmt=['%d','%d','%d' if integral else '%.17g'])
   if 'spatial' in f['obsm']:
    xy=f['obsm']['spatial'][:]
    with (target/'coordinates.tsv').open('w',encoding='utf-8',newline='') as handle:
     w=csv.writer(handle,delimiter='\t');w.writerow(['spot_id']+[f'coordinate_{i}' for i in range(xy.shape[1])]);w.writerows([[s]+list(v) for s,v in zip(ids,xy)])
  # Verify numeric round trip independently through scipy's reader.
  from scipy.io import mmread
  from scipy import sparse
  restored=mmread(target/'matrix.mtx.gz').tocsr()
  original=(sparse.csr_matrix if encoding=='csr_matrix' else sparse.csc_matrix)((values,indices,indptr),shape=shape).tocsr()
  diff=restored-original;assert diff.nnz==0 or np.max(np.abs(diff.data))<1e-12
  record=dict(source=str(p.relative_to(PROJECT)),source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),shape=shape,stored_entries=len(values),integer_valued=integral,round_trip_verified=True,text_matrix=str((target/'matrix.mtx.gz').relative_to(BASE)))
  (target/'COMPLETED.json').write_text(json.dumps(record,indent=2));manifest.append(record)
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
(OUT/'README.txt').write_text('These are readable, lossless exports of the public supplied AnnData X matrices. matrix.mtx.gz is gzip-compressed UTF-8/ASCII Matrix Market coordinate text, with 1-based spot rows and feature columns. Decompress with any gzip tool. spots.tsv and features.tsv identify the axes. coordinates.tsv preserves available spatial coordinates. These files precede this project\'s preprocessing, but are not asserted to be original sequencing reads or unprocessed instrument output. Noninteger matrices retain supplied real values. Each matrix passed a numerical round-trip check.\n',encoding='utf-8')
print('ALL READABLE INPUT EXPORTS VERIFIED',flush=True)
