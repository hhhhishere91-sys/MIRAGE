"""V2 paired evaluation fixtures. Does not import any training script or update v1."""
from pathlib import Path
import csv, hashlib, json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
V1=ROOT/'MelodyLab'
KS=(3,6,9,12,15,18,21)
HASHES={'data/samples.jsonl':'653c2b67fd7e0097993bffdc09d9ba4152499d6d6a6b556d718a15f33cb2156b',
        'model.npz':'f5579e8b1003cf8c1ec98779ad90fe04d346914bb0558424f80f39e1b4d7c864'}

def dataset(split):
    assert split in ('train','val','test')
    rows=[json.loads(s) for s in (V1/'data/samples.jsonl').read_text(encoding='utf8').splitlines()]
    rows=[r for r in rows if r['split']==split]
    return [r['id'] for r in rows],*(np.array([r[k] for r in rows]) for k in ('p','d','g'))

def plan(split,trial,k,block=False):
    """masks, per-row ordered indices of gaps. V1 masks only, fresh common reveal order."""
    assert split in ('test','val') and 0<=trial<10 and k in (*KS,24)
    base=(2200 if split=='test' else 3200)+trial
    rng=np.random.default_rng(base)
    shape=(124,24)
    if block:
        start=np.random.default_rng(base+30000).integers(0,25-k,size=(124,1))
        m=(np.arange(24)>=start)&(np.arange(24)<start+k)
    else:
        m=rng.random(shape).argsort(1).argsort(1)<k
    u=np.random.default_rng([base,10001,k,int(block)]).random(shape)
    order=np.where(m,u,2).argsort(1)[:,:k]
    return m,order

def counts(p,y,m):
    """One vector per count in original song order. Aggregate numerators before dividing."""
    p,y,m=map(np.asarray,(p,y,m))
    assert p.shape==y.shape==m.shape and p.ndim==2 and m.dtype==bool
    assert np.issubdtype(y.dtype,np.integer) and np.all((48<=y)&(y<=83))
    assert np.array_equal(p[~m],y[~m]),'visible notes changed'
    a,b=np.diff(p.astype(int)),np.diff(y.astype(int))
    touched=m[:,1:]|m[:,:-1];both=m[:,1:]&m[:,:-1]
    correct=np.sign(a)==np.sign(b)
    return {k:v.sum(1) for k,v in dict(hit=m&(p==y),total=m,
            err=m*abs(p.astype(int)-y.astype(int)),right=touched&correct,edges=touched,
            pairs=both,both_right=both&correct,repeat=both&(b==0),ref_repeat=both&(a==0)).items()}

def paired(a,b,den,iters=5000):
    """Percentage point difference A-B, and 95% CI. Input per-song totals over trials."""
    a,b,den=[np.asarray(x,dtype=float) for x in (a,b,den)]
    assert a.ndim==1 and a.shape==b.shape==den.shape and den.sum()>0
    idx=np.random.default_rng(31977).integers(len(a),size=(iters,len(a)))
    d=den[idx].sum(1)
    delta=100*(a-b)
    sample=delta[idx].sum(1)[d>0]/d[d>0]
    return [float(delta.sum()/den.sum()),*np.percentile(sample,[2.5,97.5]).tolist()]

if __name__=='__main__':
    for path,h in HASHES.items():
        assert hashlib.sha256((V1/path).read_bytes()).hexdigest()==h,path
    for split,n in [('train',1001),('val',124),('test',124)]:
        ids,p,d,g=dataset(split)
        assert len(ids)==n and p.shape==d.shape==g.shape==(n,24)
    with (V1/'results/trials.csv').open() as f:
        lines={(int(r['trial']),int(r['k'])):r for r in csv.DictReader(f) if r['method']=='line'}
    assert len(lines)==70
    for trial in range(10):
        prev=np.zeros_like(p,bool)
        for k in KS:
            m,order=plan('test',trial,k)
            assert np.all(~prev|m) and np.array_equal(np.sort(order,1),np.where(m)[1].reshape(len(p),k))
            prev=m
            y=p.copy()
            for row,mask in zip(y,m):
                ix=np.flatnonzero(~mask)
                row[:]=np.rint(np.interp(np.arange(24),ix,row[ix]))
            c=counts(p,y,m)
            assert all(c[key].sum()==int(lines[trial,k][key]) for key in ('hit','total','right','edges','err'))
    assert paired(c['hit'],c['hit'],c['total'])==[0,0,0]
    print('PASS: V1 hashes, splits, 70 masks + interpolation scores, paired CI sanity check.')
