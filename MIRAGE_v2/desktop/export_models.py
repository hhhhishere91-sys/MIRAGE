"""One-time conversion from the research checkpoints. No torch dependency at runtime."""
from pathlib import Path
import json,sys,hashlib,numpy as np,torch
home=Path(__file__).resolve().parent
sys.path[:0]=[str(home.parent),str(home.parent/'app')]
import model_registry as reg
folder=home/'weights'
folder.mkdir(exist_ok=True)
manifest={}
torch.set_num_threads(1)
for key,s in reg.MODELS.items():
    m=reg.load(key)
    net=getattr(m,'denoiser',m).eval()
    dest=folder/(key+'.npz')
    np.savez_compressed(dest,**{k:v.detach().numpy() for k,v in net.state_dict().items()})
    manifest[key]={'schedule':s['schedule'],'sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),
        'source':s['path'],'source_sha256':hashlib.sha256((home.parent/s['path']).read_bytes()).hexdigest()}
    print(key,list(net.state_dict())[:3])
(folder/'index.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
