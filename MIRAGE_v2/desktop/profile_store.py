from pathlib import Path
import json,os
from ranking import features,fit_weights
import numpy as np
stats=json.loads(Path(__file__).with_name('preference_stats.json').read_text(encoding='utf8'))
def vector(x):return (features(x)-stats['mean'])/stats['std']
class Profile:
    def __init__(self,folder=None):
        self.path=(Path(folder) if folder else Path(os.environ.get('LOCALAPPDATA',Path.home()))/'MIRAGE')/'choices.json'
        self.history=json.loads(self.path.read_text(encoding='utf8'))['history'] if self.path.exists() else []
        self.weights=self.fit(self.history)
    @staticmethod
    def fit(h):
        if not h:return np.zeros(6)
        x=np.asarray(h,dtype=float)
        if x.shape!=(len(h),6) or not np.isfinite(x).all():raise ValueError('无效的偏好记录')
        return fit_weights(x,np.ones(len(h)))
    def change(self,h):
        w=self.fit(h)
        self.path.parent.mkdir(exist_ok=True,parents=True)
        tmp=self.path.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(history=h,weights=w.tolist())),encoding='utf8')
        tmp.replace(self.path)
        self.history,self.weights=h,w
    def vote(self,a,b):self.change(self.history+[(vector(a)-vector(b)).tolist()])
    def undo(self):self.change(self.history[:-1])
    def select(self,pool):return int(np.argmax([vector(x)@self.weights for x in pool]))
