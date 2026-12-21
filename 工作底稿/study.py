from pathlib import Path
import numpy as np,sys,json,csv
root=Path(__file__).resolve().parents[1]
v=root/'MIRAGE_v2';r=v/'results';out=root/'论文插图'
sys.path[:0]=[str(v),str(root/'工作底稿/figure_lib')]
import protocol as pr
seq=json.loads((v/'release/乐谱与音频/sequences.json').read_text('utf8'))
ids,p,d,g=pr.dataset('test')
def calculate():
 f=np.load(r/'eval_dppo_full_outputs.npz')
 k=21;m=np.stack([pr.plan('test',j,k)[0] for j in range(10)])
 t=m[:,:,1:]|m[:,:,:-1];both=m[:,:,1:]&m[:,:,:-1]
 a=np.sign(np.diff(p));y=[f[n+'|random|21'].astype(int) for n in ['R3b_best','R4b_best','R3b_init','R4b_init']]
 b=[np.sign(np.diff(i)) for i in y]
 sums=lambda u:u.sum((0,2))
 for name,w in [('all',t),('same',t&(a==0)),('move',t&(a!=0)),('both',both),('one',t&~both)]:
  den=sums(w);hits=[sums(w&(i==a)) for i in b]
  print(name,den.sum(),[i.sum() for i in hits],np.round([i.sum()*100/den.sum() for i in hits],3),pr.paired(hits[0],hits[1],den),[int((w&(i==0)).sum()) for i in b])
 print('ref',((a==0)&both).sum(),both.sum())
 for key in ['B00','B21_gap','B21_R3b_best','B21_R4b_best']:
  z=seq[key]['p'];print(key,z)
if __name__=='__main__':calculate()
