from study import *
import resvg_py
I='#132C44';B='#2365B0';T='#008377';O='#BB531B';V='#734D9E';G='#53687B';L='#DCE6EF'
def start(h):
 global s,H
 H=h;s=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{h}" viewBox="0 0 1200 {h}"><rect width="1200" height="{h}" fill="white"/>']
def end(n):
 svg=''.join(s)+'</svg>'; (out/(n+'.svg')).write_text(svg,'utf8');(out/(n+'.png')).write_bytes(resvg_py.svg_to_bytes(svg_string=svg,width=3000))
def txt(x,y,a,c=I,z=24,b=0,anchor='middle'):
 s.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="Microsoft YaHei" font-size="{z}" font-weight="{700 if b else 400}" fill="{c}">{a}</text>')
def rec(x,y,w,h,c,rr=2):
 s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rr}" fill="{c}"/>')
def seg(x,y,u,v,c=L,w=2):
 s.append(f'<path d="M{x},{y} L{u},{v}" stroke="{c}" stroke-width="{w}" stroke-linecap="round"/>')
def dot(x,y,c,q=6):s.append(f'<circle cx="{x}" cy="{y}" r="{q}" fill="{c}" stroke="white" stroke-width="1.5"/>')
start(348)
for j,(tag,c) in enumerate([('原谱',I),('遮盖 12 音',B),('第 1 轮',T),('第 2 轮',T),('第 3 轮',T),('第 4 轮',T)]):
 txt(4,40+j*55,tag,c,25,1,'start')
mask,order=pr.plan('test',0,12)
assert np.array_equal(np.where(mask[0],-1,p[0]),seq['B12_gap']['p'])
for j in range(6):
 for i,x in enumerate(p[0]):
  xx=151+i*43;yy=10+j*55
  miss=j>0 and i in order[0,3*(j-1):]
  new=j>1 and i in order[0,3*(j-2):3*(j-1)]
  val=x if not j or not mask[0,i] else seq['B12_T1_steps3']['p'][i]
  rec(xx,yy,39,43,T if new else ('#E1EAF4' if miss else '#F1F5F8'),5)
  txt(xx+19.5,yy+30,'?' if miss else val,'white' if new else (B if miss else I),22,new)
end('Fig2-denoising')
rows=[i for name in ['base','dppo'] for i in csv.DictReader((r/f'eval_{name}_full_summary.csv').open(encoding='utf-8-sig')) if i['task']=='random']
def vals(model,col):return [float(i[col]) for i in rows if i['model']==model]
start(402)
for j,(nm,c) in enumerate(zip(['C1_steps3','T1_steps3','R3b_best','R4b_best'],[B,T,V,O])):
 x=175+j*240;seg(x,21,x+48,21,c,5);dot(x+24,21,c,8);txt(x+60,29,['CNN','Transformer','R3b','R4b'][j],I,23,1,'start')
for j,(title,col,lo) in enumerate([('音高命中率 / %','hit_pct',20),('走向正确率 / %','contour_pct',30)]):
 x=75+j*600;txt(x,83,title,I,25,1,'start')
 for mark in range(lo,lo+41,10):
  y=342-(mark-lo)*5.8;seg(x,y,x+480,y);txt(x-18,y+8,mark,G,21,0,'end')
 for k in range(7):txt(x+k*80,380,(k+1)*3,G,21)
 txt(x+519,380,'k',G,22)
 for nm,c in zip(['C1_steps3','T1_steps3','R3b_best','R4b_best'],[B,T,V,O]):
  for k,val in enumerate(vals(nm,col)):
   u=x+80*k;y=342-(val-lo)*5.8
   if k:seg(u-80,old,u,y,c,4)
   old=y;dot(u,y,c,6)
end('Fig3-noise')
start(365)
ci=json.loads((r/'eval_new_paired.json').read_text('utf8'))
for j,k in enumerate([12,21]):
 x=415+j*505;txt(x,34,f'随机遮盖 {k} 音',I,25,1)
 for t in [-1,-.5,0,.5,1]:
  seg(x+t*202,55,x+t*202,315,G if not t else L,2);txt(x+t*202,346,t,G,20)
 for l,key in enumerate(['R1b-T1_steps1','R2full-T1_steps3','R2Cnn-C1_steps3','R3b_best-R3b_init','R4b_best-R4b_init']):
  y=80+l*51
  if j==0:txt(10,y+9,key.split('-')[0].split('_')[0],I,23,1,'start')
  for h,(col,c) in enumerate([('hit',B),('contour',O)]):
   d0=ci[f'{key}|random|k={k}|{col}'];a,b=d0['ci95'];q=y+h*18-9
   seg(x+202*a,q,x+202*b,q,c,4);dot(x+202*d0['diff_pp'],q,c,7)
end('Fig4-effects')
start(353)
for j,(name,C) in enumerate([('R3b   块内分轮',V),('R4b   整块并行',O)]):
 x=10+j*610;txt(x,35,name,C,27,1,'start')
 for i,(label,a,b) in enumerate([('原谱同音',1508/5447,2878/5447),('原谱上行或下行',9263/22770,6496/22770),('总计',10771/28217,9374/28217)]):
  y=82+i*95;txt(x,y,label,I,23,0,'start');v0=[a,b][j];txt(x+557,y,f'{100*v0:.2f}%',C,24,1,'end')
  rec(x,y+15,555,24,'#EDF2F6');rec(x,y+15,v0*555,24,C)
end('Fig5-direction')
start(395)
for i in range(24):
 xx=173+i*42
 txt(xx,30,i+1,G,19)
 if i in [8,16]:seg(xx-21,43,xx-21,375,G,1.5)
 if not seq['B21_gap']['p'][i]<0:rec(xx-19,46,38,330,'#DBF4EC')
for j,(key,name,c) in enumerate([('B00','原谱',I),('B21_R3b_best','R3b',V),('B21_R4b_best','R4b',O)]):
 y=132+j*112;txt(6,y-28,name,c,26,1,'start')
 for h in range(5):seg(151,y-h*18,1166,y-h*18,'#C7D3DC',1.4)
 for i,m in enumerate(seq[key]['p']):
  x=173+i*42;o={60:-2,62:-1,64:0,67:2}[m];cy=y-9*o
  if o==-2:seg(x-15,cy,x+15,cy,I,2)
  s.append(f'<ellipse cx="{x}" cy="{cy}" rx="11" ry="7.7" transform="rotate(-18 {x} {cy})" fill="{c}"/>')
  seg(x+10,cy,x+10,cy-45,c,2.3)
 for h in [60,64,67]:txt(127,y-9*{60:-2,64:0,67:2}[h]+6,{60:'C4',64:'E4',67:'G4'}[h],G,17)
end('Fig6-score')
start(390)
for j,(name,c) in enumerate(zip(['B00','C01','C02','C03'],[I,T,B,O])):
 y=85+j*95;txt(4,y-20,['原谱','τ = 0.7','τ = 1.0','τ = 1.3'][j],c,24,1,'start')
 arr=seq[name]['p'];u=143;unit=1016/sum(np.array(seq[name]['d'])+seq[name]['g'])
 for n in [60,67,74]:seg(137,y-(n-55)*3.4,1170,y-(n-55)*3.4,L,1.3)
 for m,dd,gg in zip(arr,seq[name]['d'],seq[name]['g']):
  u+=gg*unit;rec(u,y-(m-55)*3.4-4,dd*unit-2,8,c);u+=dd*unit
end('Fig7-generation')

