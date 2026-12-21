import os,hashlib,json,math,functools
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
INDEX=json.loads((ROOT/'weights/index.json').read_text(encoding='utf8'))

@functools.lru_cache(None)
def weights(key):
    f=ROOT/'weights'/(key+'.npz')
    if hashlib.sha256(f.read_bytes()).hexdigest()!=INDEX[key]['sha256']:
        raise ValueError('模型文件校验失败 '+key)
    with np.load(f) as z:return dict(z)

def softmax(x):
    z=np.exp(x-x.max(-1,keepdims=True))
    return z/z.sum(-1,keepdims=True)

def logits(key,p,d,g):
    w=weights(key);n=len(p)
    ids=np.where(p<0,36,p-48)
    ds,gs=d.astype('f')[:,None]/36,g.astype('f')[:,None]/36
    rs=np.full_like(ds,(p<0).mean())
    if 'net.0.weight' in w:
        x=np.concatenate([np.eye(37,dtype='f')[ids],ds,gs,rs],1)
        for i in (0,2,4):
            b='net.'+str(i)+'.';kernel=w[b+'weight']
            k=kernel.shape[2];pad=np.pad(x,((k//2,k//2),(0,0)))
            window=np.lib.stride_tricks.sliding_window_view(pad,k,axis=0)
            x=window.reshape(n,-1)@kernel.reshape(len(kernel),-1).T+w[b+'bias']
            if i!=4:x=np.maximum(x,0)
        return x
    def linear(x,b):return x@w[b+'.weight'].T+w[b+'.bias']
    def norm(x,b):
        y=x-x.mean(-1,keepdims=True)
        return y/np.sqrt((y*y).mean(-1,keepdims=True)+1e-5)*w[b+'.weight']+w[b+'.bias']
    x=w['pitch.weight'][ids]+w['position.weight'][:n]+linear(ds,'duration')+linear(gs,'gap')+linear(rs,'ratio')
    for i in range(2):
        b=f'encoder.layers.{i}.'
        a=b+'self_attn.'
        q,k,v=(x@w[a+'in_proj_weight'].T+w[a+'in_proj_bias']).reshape(n,3,4,12).transpose(1,2,0,3)
        z=softmax((q@k.transpose(0,2,1))/math.sqrt(12))@v
        x=norm(x+linear(z.transpose(1,0,2).reshape(n,48),a+'out_proj'),b+'norm1')
        z=linear(x,b+'linear1')
        erf=np.fromiter(map(math.erf,(z*0.70710678).ravel()),dtype='f',count=z.size).reshape(z.shape)
        x=norm(x+linear(.5*z*(1+erf),b+'linear2'),b+'norm2')
    return linear(x,'out')

def fill(key,p,d,g,order,rng=None,temp=1.,schedule=None):
    y=p.copy();method=schedule or INDEX[key]['schedule']
    blocks=[order] if method not in ('r3','r4') else [order[order//8==b] for b in range(3)]
    size={'r3':3,'r4':8,'steps3':3,'steps1':1,'one':24}[method]
    for block in blocks:
        for start in range(0,len(block),size):
            pos=block[start:start+size]
            z=logits(key,y,d,g)[pos]
            if rng is None: action=z.argmax(-1)
            else:action=(rng.random((len(pos),1))>softmax(z/temp).cumsum(-1)).sum(1).clip(0,35)
            y[pos]=action+48
    return y

def candidates(key,p,d,g,seed=42,temp=1.,schedule=None):
    if not 2<=len(p)<=128 or not np.all((p==-1)|((p>=48)&(p<=83))):raise ValueError('音高范围为 C3 至 B5。')
    if not (p<0).any():raise ValueError('请用 ? 标出缺音，或选择随机遮盖。')
    rng=np.random.default_rng(seed);pool=[]
    for i in range(24):
        y=p.copy()
        for a in range(0,len(p),24):
            end=min(len(p),a+24);start=max(0,end-24)
            window=slice(start,end)
            pos=np.flatnonzero(y[window]<0)
            if len(pos):
                y[window]=fill(key,y[window],d[window],g[window],pos if not i else rng.permutation(pos),rng if i else None,temp,schedule)
        if not any(np.array_equal(y,r) for r in pool):pool.append(y)
        if len(pool)==8:break
    return pool
