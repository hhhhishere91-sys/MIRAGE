from pathlib import Path
import sys,json,numpy as np
from html import escape
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'工作底稿/figure_lib'),str(root/'MIRAGE_v2/desktop')]
import resvg_py, inference
data=json.loads((root/'MIRAGE_v2/release/乐谱与音频/sequences.json').read_text('utf8'))
p,d,g=[np.array(data['B00'][k]) for k in 'pdg']
gap=np.array(data['B12_gap']['p'])
pool=inference.candidates('R3b',gap,d,g)
out=root/'论文插图'
out.mkdir(exist_ok=True)
ink='#132C44';gray='#486075';line='#CEDAE3';blue='#2463B2';teal='#008374';gold='#B95819';purple='#704AA4';white='white'
S=['<svg xmlns="http://www.w3.org/2000/svg" width="1500" height="948" viewBox="0 0 1500 948">']
add=S.append
def rect(x,y,w,h,c,r=0,b='none',bw=1.5):
 add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}" stroke="{b}" stroke-width="{bw}"/>')
def txt(x,y,t,size=19,c=ink,b=False,a='middle',font='Arial'):
 add(f'<text x="{x}" y="{y}" font-family="{font}" font-size="{size}" font-weight="{700 if b else 400}" fill="{c}" text-anchor="{a}">{escape(t)}</text>')
def path(d,c=gray,w=2,dash='',fill='none'):
 add(f'<path d="{d}" stroke="{c}" stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round" fill="{fill}" stroke-dasharray="{dash or "none"}"/>')
def arr(x,y,X,Y=None,c=gray):
 if Y==None:Y=y
 path(f'M{x} {y} L{X-8} {Y}',c,2.3)
 path(f'M{X-11} {Y-5} l10 5 -10 5 Z',c,1,fill=c)
def back(x,y,X,Y,h,c):
 path(f'M{x} {y} V{h} H{X} V{Y+7}',c,2.2,'7 6')
 path(f'M{X-5} {Y+10} l5 -10 5 10 Z',c,1,fill=c)
def group(t):
 add(f'<g id="{t}">')
def end():add('</g>')
def title(y,k,t,c,s):
 rect(32,y-25,32,32,c,6)
 txt(48,y-1,k,22,white,True)
 txt(78,y,t,26,ink,True,'start')
 txt(1466,y,s,18,c,True,'end')
def roll(x,y,w,h,v,color,flag=False):
 lo=min(58,min(v)-1);hi=max(69,max(v)+1)
 for i in range(5):path(f'M{x} {y+h*i/4} h{w}',line,1)
 step=w/len(v)
 for i,m in enumerate(v):
  xx=x+step*i
  if flag and gap[i]<0:rect(xx,y,step,h,'#EEE7F8')
  rect(xx+0.7,y+(hi-m)*h/(hi-lo)-3.2,step-1.4,6.4,color if not flag or gap[i]<0 else gray,1.4)
def token(x,y,t,c,light):
 rect(x,y,30,33,light,5)
 txt(x+15,y+23,t,18,c,True)
rect(0,0,1500,948,white)
group('heading')
for i,j in enumerate([0,2,1,3,4]):rect(33+i*9,42-j*6,7,10,teal if i>=3 else blue,1)
txt(92,53,'MIRAGE',38,ink,True,'start')
path('M279 23 V56',line,2)
txt(301,49,'Melody reconstruction with discrete diffusion and preference learning',24,gray,False,'start')
path('M32 76 H1468',ink,2)
end()
group('pretraining')
title(119,'A','Masked diffusion pretraining',blue,'1,249 folk melody excerpts   /   24 notes per excerpt')
txt(173,169,'Original melody',21,ink,True)
roll(49,197,256,73,p,blue)
for j,m in enumerate(['G4','E4','C4']):txt(43,214+j*22,m,13,gray,False,'end')
txt(173,310,'Pitch + duration + rests',18,gray)
arr(316,225,359)
txt(525,169,'Forward masking',21,ink,True)
order=np.r_[np.flatnonzero(gap<0),np.flatnonzero(gap>=0)]
for j,t in enumerate([0,4,8]):
 y=188+j*39
 txt(410,y+16,f't = {t}',17,gray,False,'end')
 for i in range(24):
  x=422+i*11
  if i in order[:3*t]:
   rect(x,y,9,21,'#E3EBF2',2)
   path(f'M{x+2} {y+11} h5','#8194A7',1.5)
  else:rect(x,y,9,21,blue,2)
txt(539,310,'Hide 3 more pitches per step',18,gray)
arr(698,225,748)
txt(914,169,'Conditional denoiser',21,ink,True)
for j,(name,desc) in enumerate([('CNN','3 convolution layers'),('Transformer','2 layers · 4 heads')]):
 y=183+j*76
 rect(760,y,307,60,'#EDF4FC',8,'#B5CFEF')
 txt(847,y+25,name,19,blue,True,'start')
 txt(847,y+47,desc,16,gray,False,'start')
 for a in range(3):
  for b in range(4):
   color=blue if (j==0 and a<=b<=a+1) or (j==1 and (a+b)%3==0) else '#A9C6EB'
   rect(776+b*14,y+11+a*14,11,11,color,2)
txt(913,256,'or',15,gray,True)
arr(1080,225,1135)
txt(1297,169,'Masked pitch prediction',21,ink,True)
for i,k in enumerate(['D4','?','?','E4','E4','?','E4','?']):
 x=1159+i*35
 token(x,186,k,blue if k!='?' else gray,'#EAF2FC' if k!='?' else '#E5EAF0')
 if k=='?':path(f'M{x+15} 223 v13 m-4 -4 l4 5 4 -5',teal,1.7)
 token(x,242,['D4','G4','E4','E4','E4','E4','E4','D4'][i],teal if k=='?' else gray,'#D7F2EA' if k=='?' else '#F2F5F7')
txt(1297,307,'Targets at hidden notes only',18,gray)
back(1297,318,913,325,350,blue)
rect(998,333,211,30,white)
txt(1103,356,'Cross-entropy loss',18,blue,True)
path('M32 378 H1468',line,1.5)
end()
group('policy_optimization')
title(419,'B','Policy fine-tuning',gold,'Optional   /   PPO with a frozen reference policy')
txt(172,467,'Pretrained weights',21,ink,True)
rect(45,487,253,49,'#EDF4FC',7,'#BAD2EE')
txt(171,518,'Trainable policy',19,blue,True)
rect(45,552,253,46,'#F3F6F9',7,line)
txt(171,581,'Frozen reference',18,gray,True)
arr(310,511,354)
txt(610,467,'Reverse sampling schedules',21,ink,True)
for j,(nm,desc) in enumerate([('PPO','1 note'),('PPO','3 notes'),('DPPO-style','sequential'),('Block PPO','parallel')]):
 y=482+j*31
 txt(365,y+17,nm,17,ink,True,'start')
 txt(476,y+17,desc,16,gray,False,'start')
 for i in range(24):
  xx=583+i*11.3
  if j>=2 and i%8==0:rect(xx-2,y-2,90,24,'none',4,'#DFA374',1.1)
  color=['#BB531B','#DF8044','#F3B988'][i//8 if j==3 else (i%8//3 if j==2 else (i//(3 if j else 1))%3)]
  rect(xx,y+1,8.7,18,color,1.4)
arr(869,534,908)
txt(1015,467,'Completed phrase',20,ink,True)
roll(921,491,190,83,pool[0],teal)
txt(1015,601,'Terminal reward',17,gray)
arr(1125,534,1162)
txt(1310,467,'Reward mixture',21,ink,True)
for j,(n,v) in enumerate([('Pitch accuracy',45),('Contour match',40),('Interval similarity',15)]):
 y=489+j*40
 txt(1181,y+15,n,17,ink,False,'start')
 txt(1441,y+15,f'{v}%',18,gold,True,'end')
 rect(1181,y+22,260,6,'#F5EAE3',3)
 rect(1181,y+22,v*2.6,6,gold,3)
path('M1310 608 V642 H326 V530 H307',gold,2.2,'7 5')
path('M308 525 l-10 5 10 5 Z',gold,1,fill=gold)
path('M299 575 H326',gold,2,'6 5')
rect(559,625,495,30,white)
txt(806,648,'Clipped policy update + KL regularization',19,gold,True)
path('M32 670 H1468',line,1.5)
end()
group('local_inference')
title(711,'C','Local reconstruction and preference ranking',purple,'Inference   /   Generator weights remain fixed')
txt(166,761,'Incomplete input',21,ink,True)
for i,k in enumerate(['D4','?','?','E4','E4','?','E4','?']):
 token(32+i*34,797,k,purple if k=='?' else gray,'#EDE5F9' if k=='?' else '#E9EFF4')
txt(167,868,'First 8 of 24 notes',17,gray)
arr(313,814,357)
rect(370,761,208,107,'#E8F7F3',9,'#9BCFC3')
path('M465 794 v-7 a9 9 0 0 1 18 0 v7',teal,3)
rect(460,793,28,19,teal,3)
txt(474,835,'Frozen generator',19,teal,True)
txt(474,856,'Base or fine-tuned',16,gray)
arr(590,814,631)
txt(771,761,'Candidate melodies',21,ink,True)
for j in range(2):
 txt(653,796+j*49,'AB'[j],18,purple,True)
 roll(674,775+j*49,216,36,pool[j],purple,True)
txt(773,888,'Up to 8 unique samples',17,gray)
arr(905,814,948)
rect(961,760,259,107,'#F5F0FB',9,'#CFBCE7')
txt(1090,790,'Bradley–Terry ranker',19,purple,True)
txt(1090,819,'6 musical features',17,gray)
txt(1090,848,'score = wᵀ φ(x)',21,ink,False,'middle','Cambria')
arr(1233,814,1272)
txt(1370,761,'Top candidate',20,ink,True)
roll(1284,783,173,60,pool[1],purple,True)
txt(1370,879,'Illustrative choice: B',16,gray)
back(857,898,1090,873,922,purple)
rect(877,903,192,32,white)
txt(973,928,'A/B vote updates w',17,purple,True)
end()
add('</svg>')
svg=''.join(S)
(out/'Fig1-MIRAGE.svg').write_text(svg,'utf8')
for w,n in [(1500,'preview'),(4500,'Fig1-MIRAGE')]:
 (out/(n+'.png')).write_bytes(resvg_py.svg_to_bytes(svg_string=svg,width=w))
