"""CPU inference, audio and melody I/O. Only NumPy and the standard library."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
from pathlib import Path
import io, wave, re, struct
import numpy as np
BASE=Path(__file__).resolve().parent
with np.load(BASE/'model.npz') as model: WEIGHTS=[model['w'+str(i)] for i in range(6)]
def predict(p,d,g):
    p,d,g=map(np.asarray,(p,d,g))
    mask=p<0
    x=np.eye(37,dtype='f')[np.where(mask,36,p-48)]
    x=np.concatenate([x,np.minimum(d,8)[...,None]/8,np.minimum(g,8)[...,None]/8,
                      np.broadcast_to(mask.mean(1,keepdims=True),p.shape)[...,None]],2).astype('f')
    for i in (0,2,4):
        w,b=WEIGHTS[i:i+2];k=w.shape[2];h=k//2
        t=np.pad(x,((0,0),(h,h),(0,0)))
        x=sum(t[:,j:j+p.shape[1]]@w[:,:,j].T for j in range(k))+b
        if i!=4:x=np.maximum(x,0)
    return x
def soft(x,temp=1):
    y=np.exp((x-x.max(-1,keepdims=True))/temp)
    return y/y.sum(-1,keepdims=True)
def reverse(p,d,g,rng,temp=0,trace=None,parallel=False):
    p=np.asarray(p).copy();n=p.shape[1];chunk=max(1,(n+7)//8)
    if trace is not None:trace.append(p[0].tolist())
    while (p<0).any():
        z=predict(p,d,g)
        cand=z.argmax(2) if temp==0 else (rng.random(p.shape+(1,))>soft(z,temp).cumsum(2)).sum(2).clip(0,35)
        priority=np.where(p<0,rng.random(p.shape),2)
        take=(p<0)&(priority.argsort(1).argsort(1)<(n if parallel else chunk))
        p[take]=cand[take]+48
        if trace is not None:trace.append(p[0].tolist())
    return p
def detect(p,d,g,k):
    # Leave-one-out: hide the target before calculating its observed-note probability.
    n=p.shape[1];s=np.empty(p.shape)
    for i in range(n):
        q=p.copy();q[:,i]=-1
        s[:,i]=soft(predict(q,d,g)[:,i])[np.arange(len(q)),p[:,i]-48]
    return s.argsort(1).argsort(1)<k
def interpolate(q):
    r=q.copy()
    for row in r:
        ix=np.flatnonzero(row>=0)
        if len(ix):row[:]=np.rint(np.interp(np.arange(len(row)),ix,row[ix]))
    return r
def demo(s):
    scale=[60,62,64,65,67,69,71];p=[];d=[];g=[];rest=0
    for a in s.replace('|',' ').split():
        m=re.fullmatch(r"([1-7?0])([',]?)(?:[:：](\d+))?",a)
        if not m:raise ValueError('请用空格分开简谱音符，例如 1 2 3 5:8 或 1 ? 3 5。')
        t,o,length=m.groups();length=int(length or 4)
        if not 1<=length<=32:raise ValueError('每个时值限 1 至 32 格。')
        if t=='0':rest+=length;continue
        p.append(-1 if t=='?' else scale[int(t)-1]+{"'":12,",":-12,"":0}[o])
        d.append(length);g.append(rest);rest=0
    if not 2<=len(p)<=128 or sum(d)+sum(g)>1200:raise ValueError('请用 2 至 128 个音，总时值不超过 1200 格。')
    if rest:raise ValueError('请将休止写在音符前或音符之间。')
    return tuple(np.array([arr],dtype=int) for arr in (p,d,g))
SONGS={'小星星':'1 1 5 5 | 6 6 5:8 | 4 4 3 3 | 2 2 1:8',
       '欢乐颂':"3 3 4 5 | 5 4 3 2 | 1 1 2 3 | 3:6 2:2 2:8",
       '两只老虎':"1 2 3 1 | 1 2 3 1 | 3 4 5:8 | 3 4 5:8 | 5:2 6:2 5:2 4:2 3 1 | 5:2 6:2 5:2 4:2 3 1 | 1 5, 1:8 | 1 5, 1:8"}
def notes(p):
    return ' '.join('?' if x<0 else 'C C# D D# E F F# G G# A A# B'.split()[int(x)%12]+str(int(x)//12-1) for x in p)
def audio(p,d,g,bpm=108):
    rate=22050;unit=rate*60/bpm/4;parts=[]
    for x,n,r in zip(p,d,g):
        if r:parts.append(np.zeros(round(unit*r)))
        t=np.arange(round(unit*n))/rate
        if x<0:parts.append(np.zeros_like(t));continue
        a=2*np.pi*440*2**((float(x)-69)/12)*t
        env=np.minimum(1,t/.008)*np.minimum(1,(t[-1]-t)/.045)*np.exp(-1.25*t)
        parts.append(env*(np.sin(a)+.30*np.sin(2*a)+.11*np.sin(3*a)))
    f=io.BytesIO()
    with wave.open(f,'wb') as w:
        w.setparams((1,2,rate,0,'NONE',''));w.writeframes((np.concatenate(parts)*17000).astype('<i2').tobytes())
    return f.getvalue()
def midi(p,d,g,bpm=108):
    def vl(n):
        z=[int(n)&127];n=int(n)>>7
        while n:z.insert(0,(n&127)|128);n>>=7
        return bytes(z)
    tr=b'\x00\xff\x51\x03'+round(60000000/bpm).to_bytes(3,'big');rest=0
    for x,n,r in zip(p,d,g):
        rest+=int(r)*120
        if x<0:rest+=int(n)*120;continue
        tr+=vl(rest)+bytes([144,int(x),80])+vl(int(n)*120)+bytes([128,int(x),0]);rest=0
    tr+=vl(rest)+b'\xff\x2f\x00'
    return b'MThd'+struct.pack('>IHHH',6,0,1,480)+b'MTrk'+struct.pack('>I',len(tr))+tr
