from pathlib import Path
import csv,sys
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'工作底稿/figure_lib'))
import resvg_py
out=root/'论文插图';out.mkdir(exist_ok=True)
S=['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="448" viewBox="0 0 1200 448"><rect width="1200" height="448" fill="white"/>']
I='#142E48';T='#007B70';G='#53687B';B='#A3B6CD';L='#DFE7EE'
def text(x,y,t,c=I,z=21,a='middle',b=400):
 S.append(f'<text x="{x}" y="{y}" font-family="Microsoft YaHei" font-size="{z}" font-weight="{b}" text-anchor="{a}" fill="{c}">{t}</text>')
def line(x,y,u,v,c=L,w=2):
 S.append(f'<path d="M{x} {y} L{u} {v}" stroke="{c}" stroke-width="{w}"/>')
def dot(x,y,c,r):
 S.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}" stroke="white" stroke-width="1.5"/>')
names={'C1_one':'C1 一次','C1_steps3':'C1 三音','T1_one':'T1 一次','T1_steps1':'T1 逐音','T1_steps3':'T1 三音','R3b_best':'R3b','R4b_best':'R4b'}
for a in ('R1b','R2Cnn','R2full','R2A','R2Pc'):names[a]=a
data=[d for tag in ('base','rl','dppo') for d in csv.DictReader((root/f'MIRAGE_v2/results/eval_{tag}_full_summary.csv').open(encoding='utf-8-sig')) if d['task']=='random' and d['model'] in names]
text(16,29,'走向正确率（%）',G,22,'start')
for x,c,t in [(823,T,'非支配方案'),(1020,B,'被支配方案')]:
 dot(x,20,c,9);text(x+18,28,t,G,21,'start')
output=[]
for j,k in enumerate((12,21)):
 left=66+600*j;top=106;bottom=359
 text(left+248,75,f'随机遮盖 {k} 音',I,26,b=700)
 xmin,xmax,ymin,ymax,step=((34,41,48,55,1) if not j else (23,26.5,30,44,2))
 X=lambda a:left+(a-xmin)*494/(xmax-xmin)
 Y=lambda a:bottom-(a-ymin)*253/(ymax-ymin)
 for t in range(ymin,ymax+1,step):
  line(left,Y(t),left+494,Y(t));text(left-13,Y(t)+7,t,G,19,'end')
 for t in range(8):
  a=xmin+t*step**-1;text(X(a),390,f'{a:g}',G,19);line(X(a),bottom,X(a),bottom+6,G)
 text(left+248,432,'音高命中率（%）',G,22)
 D={names[d['model']]:(float(d['hit_pct']),float(d['contour_pct'])) for d in data if int(d['k'])==k}
 assert len(D)==12
 F=sorted([n for n,(p,c) in D.items() if not any(q>=p and b>=c and (q>p or b>c) for q,b in D.values())],key=D.get)
 print(k,F)
 for n,(p,c) in D.items():
  output.append((k,n,p,c,int(n in F)))
  if n not in F:dot(X(p),Y(c),B,7)
 for n in F:
  p,c=D[n];x,y=X(p),Y(c);dot(x,y,T,9)
  dx,dy=({'R2Cnn':(-17,-11),'C1 一次':(0,34)} if not j else {'C1 三音':(17,-9),'R2Cnn':(18,28),'R1b':(0,-16),'R3b':(-17,23),'C1 一次':(0,-17),'R4b':(-17,0),'T1 一次':(-17,3)})[n]
  text(x+dx,y+dy,n,T,20,'start' if dx>0 else 'end' if dx<0 else 'middle',700)
S.append('</svg>');svg=''.join(S)
(out/'Fig8-Pareto.svg').write_text(svg,'utf8')
(out/'Fig8-Pareto.png').write_bytes(resvg_py.svg_to_bytes(svg_string=svg,width=3000))
with (out/'Fig8-Pareto.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['k','方案','音高命中率(%)','走向正确率(%)','非支配']);w.writerows(output)

