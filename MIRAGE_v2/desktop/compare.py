import sys,torch,json
import numpy as np
import inference as lab
from notation import parse
sys.path.extend([str(lab.ROOT.parent),str(lab.ROOT.parent/'app')])
import model_registry as reg
import protocol
torch.set_num_threads(1)
_,p,d,g=protocol.dataset('test')
data=[(np.where(protocol.plan('test',0,k)[0][0],-1,p[0]),d[0],g[0]) for k in (3,12,21,24)]
data.append(tuple(x[0] for x in parse('1 1 5 5 ? ? 5:8 4 4 3 3 2 2 1:8')))
checks={}
for key in reg.MODELS:
    model=reg.load(key);net=getattr(model,'denoiser',model).eval()
    err=0
    for x,t,r in data:
        with torch.no_grad():
            target=net(*(torch.tensor(y[None]) for y in (x,t,r)))[0].numpy()
        z=lab.logits(key,x,t,r)
        err=max(err,float(abs(target-z).max()))
        assert np.array_equal(z.argmax(-1),target.argmax(-1)),key
        if len(x)==24:
            base=reg.generate_candidates(key,x,t,r,n=1)[0]
            np.testing.assert_array_equal(lab.fill(key,x,t,r,np.flatnonzero(x<0)),base)
    assert err<1e-4
    checks[key]=dict(max_error=err,star=lab.fill(key,x,t,r,np.flatnonzero(x<0)).tolist())
    print(key,err,checks[key]['star'][4:6])
(lab.ROOT/'checks.json').write_text(json.dumps(checks,indent=2))
