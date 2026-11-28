"""Opt-in post-training analysis; never changes training or model selection."""
import os
from pathlib import Path
import numpy as np
from sklearn.neighbors import NearestNeighbors

_counter = 0

def corrected_attention(attention, support, spatial, reference, n_neighbors=8):
    global _counter
    Path(os.environ['MAGE_INTERPRET_EXPORT']).parent.mkdir(parents=True, exist_ok=True)
    a=attention.detach().float().cpu().numpy()
    if not np.isfinite(a).all() or (a<0).any() or not np.allclose(a.sum(1),1,atol=1e-5):
        raise ValueError('Attention is not a finite row stochastic matrix')
    if support is None: raise ValueError('Actual graph support required')
    s=support.detach().cpu().numpy().astype(bool)
    n=len(a); degree=s.sum(1)
    if (degree==0).any(): raise ValueError('Repaired attention cannot have empty support')
    if np.any(a[~s]!=0): raise ValueError('Attention leaked outside effective support')
    effective=degree
    entropy=-(a*np.log(np.maximum(a,1e-30))).sum(1)
    normalized=np.full(n,np.nan); valid=effective>1
    normalized[valid]=entropy[valid]/np.log(effective[valid])
    xy=np.asarray(spatial); ref=np.asarray(reference)
    k=min(n_neighbors,n-1)
    candidates=NearestNeighbors(n_neighbors=k+1).fit(xy).kneighbors(xy,return_distance=False)
    idx=np.array([row[row!=i][:k] for i,row in enumerate(candidates)])
    weights=np.take_along_axis(a,idx,axis=1); cross=ref[idx]!=ref[:,None]
    boundary=cross.any(1)
    def mean(x): return float(np.mean(x)) if np.size(x) else None
    np.savez_compressed(os.environ['MAGE_INTERPRET_EXPORT']+f'.attention{_counter+1}.npz',
        entropy=entropy,normalized_entropy=normalized,support_degree=degree,
        neighbors=idx,neighbor_weights=weights,boundary=boundary,cross=cross)
    _counter+=1
    return dict(mean_entropy=mean(entropy),mean_normalized_entropy=mean(normalized[valid]),
        normalized_defined_rows=int(valid.sum()),zero_support_rows=int((degree==0).sum()),
        single_support_rows=int((degree==1).sum()),
        boundary_entropy=mean(entropy[boundary]),interior_entropy=mean(entropy[~boundary]),
        mean_attention_across_boundary_spatial_neighbor=mean(weights[cross]),
        mean_attention_within_domain_spatial_neighbor=mean(weights[~cross]),
        n_boundary_pairs=int(cross.sum()),n_interior_pairs=int((~cross).sum()),
        convention='positive mixed support; empty rows use original spatial support, spatial isolates use self only; no empty support; self excluded from boundary neighbors')
