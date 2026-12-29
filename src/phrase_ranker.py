"""Offline ranking of English intents using calibrated video-to-text log likelihoods."""
from __future__ import annotations
import numpy as np

def features(scores, lengths, background):
    """Input [queries, intents, variants], [intents, variants], [calibration clips, intents, variants]."""
    x,L,b = (np.asarray(a,dtype=np.float64) for a in (scores,lengths,background))
    if x.ndim!=3 or L.shape!=x.shape[1:] or b.ndim!=3 or b.shape[1:]!=L.shape or len(b)<2:
        raise ValueError('Inconsistent shapes or missing background')
    if not all(np.isfinite(a).all() for a in (x,L,b)) or (L<=0).any():
        raise ValueError('Expected finite likelihoods and positive token counts')
    delta=x-b.mean(0)
    lift=delta/np.sqrt(L)
    z=delta/np.maximum(1.5,b.std(0))
    raw=x/L
    # No candidate identity, location in the list, or label-frequency feature.
    return np.stack([lift.mean(2),np.median(lift,axis=2),lift.max(2),lift.min(2),
                     z.mean(2),raw.mean(2),raw.max(2),raw.min(2),
                     (delta/L).mean(2),delta.mean(2),
                     np.broadcast_to(np.log(L).mean(1),x.shape[:2]),
                     np.minimum(z,6.).mean(2)],axis=-1)

def fit_pairwise(X,labels,penalty=.015,steps=300):
    """Listwise contrastive calibration. Correct intent versus all other intents in each training clip."""
    y=np.asarray(labels,dtype=int)
    if X.ndim!=3 or len(y)!=len(X) or (y<0).any() or (y>=X.shape[1]).any():
        raise ValueError('Training label out of bounds')
    scale=np.maximum(X.std((0,1)),1e-4)
    delta=(X-X[np.arange(len(y)),y,None,:])/scale
    beta=np.zeros(X.shape[2]);m=np.zeros_like(beta);v=np.zeros_like(beta)
    for i in range(1,steps+1):
        s=delta@beta
        p=np.exp(s-s.max(1,keepdims=True))
        p/=p.sum(1,keepdims=True)
        g=np.einsum('ij,ijk->k',p,delta)/len(y)+penalty*beta
        m=.9*m+.1*g;v=.999*v+.001*g*g
        beta-=.04*(m/(1-.9**i))/(np.sqrt(v/(1-.999**i))+1e-8)
    return (beta/scale).tolist()

def score(X,method,weights=None):
    if method=='mean':return X[...,0]
    if method=='median':return X[...,1]
    if method=='normalized':return X[...,4]
    if method=='calibrated':
        if weights is None or np.shape(weights)!=(X.shape[-1],):raise ValueError('Missing calibration weights')
        return X@np.asarray(weights)
    raise ValueError('Unknown method')

def top_three(values,phrases,margin_threshold):
    """Never speak automatically. Let the caller confirm or edit the draft."""
    values=np.asarray(values,dtype=float)
    if len(values)!=len(phrases) or values.ndim!=1 or len(values)<2 or not np.isfinite(values).all():
        raise ValueError('Expected at least two valid candidates')
    ids=np.argsort(-values,kind='stable')[:3]
    margin=float(values[ids[0]]-values[ids[1]])
    return dict(choices=[phrases[i] for i in ids],margin=margin,uncertain=bool(margin<=0 or margin<margin_threshold),
                selected=None,auto_speak=False)
