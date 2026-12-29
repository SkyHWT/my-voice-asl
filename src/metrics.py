"""Paired repeated candidate draws, out-of-bank check, and source-video clustered uncertainty."""
import numpy as np

def draw(labels,count,pool,repeats=200,seed=11):
    if pool<=count:raise ValueError('More distinct intents than the requested bank size are required')
    gen=np.random.default_rng(seed)
    indices=np.arange(pool)
    inside=np.zeros((len(labels),repeats,count),dtype=np.int32)
    outside=np.empty_like(inside)
    for i,target in enumerate(labels):
        others=indices[indices!=target]
        inside[i,:,0]=target
        inside[i,:,1:]=np.stack([gen.choice(others,count-1,replace=False) for _ in range(repeats)])
    rng=np.random.default_rng(seed+879)
    for i,target in enumerate(labels):
        others=indices[indices!=target]
        outside[i]=np.stack([rng.choice(others,count,replace=False) for _ in range(repeats)])
    return inside,outside

def evaluate(X,scenes,valid):
    ii,oo=scenes
    a=np.arange(len(X))[:,None,None]
    pos=X[a,ii];neg=X[a,oo]
    # Failed inference cannot contribute a correct answer. Ties are conservative.
    rank=1+(pos[:,:,1:]>=pos[:,:,:1]).sum(2)
    rank[~valid]=pos.shape[-1]+1
    def margin(samples):
        v=np.partition(samples,-2,axis=2)
        return v[:,:,-1]-v[:,:,-2]
    return dict(top1=(rank==1).mean(1),top3=(rank<=3).mean(1),right=rank==1,positive=margin(pos),negative=margin(neg),valid=valid)

def rejection(data,threshold=None):
    right=data['right'];scores=data['positive']
    if threshold is None:threshold=float(np.quantile(scores[right],.20)) if right.any() else 1e9
    accept=(scores>=threshold)&data['valid'][:,None]&(scores>0)
    reject_controls=(data['negative']>=threshold)&data['valid'][:,None]&(data['negative']>0)
    return dict(threshold=threshold,correct_shown=float((right&accept).mean()),incorrect_shown=float((~right&accept).mean()),
                coverage=float(accept.mean()),out_of_bank_shown=float(reject_controls.mean()))
def resample(values,sources):
    x=np.asarray(values,dtype=float);sources=np.asarray(sources)
    keys,ix=np.unique(sources,return_inverse=True)
    sums=np.bincount(ix,weights=x);ns=np.bincount(ix)
    ids=np.random.default_rng(4).integers(0,len(keys),(2000,len(keys)))
    results=sums[ids].sum(1)/ns[ids].sum(1)
    return dict(n=len(x),sources=len(keys),mean=float(x.mean()),ci95=np.quantile(results,[.025,.975]).tolist())
