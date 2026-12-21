"""Create the companion listening set from archived predictions, preserving timings."""
import json, wave, csv
from xml.etree import ElementTree as ET
import numpy as np
import scoreio,notation as jp,inference as lab
base=lab.ROOT.parent
folder=base/'release'/'乐谱与音频'
folder.mkdir(exist_ok=True,parents=True)
data=[x for x in map(json.loads,(base.parent/'MelodyLab/data/samples.jsonl').read_text(encoding='utf8').splitlines()) if x['split']=='test']
p=np.array([r['p'] for r in data])
def read(kind,which='outputs'):
    return np.load(base/'results'/f'eval_{kind}_full_{which}.npz')
masks=read('dppo','tasks')
sup,rl,dp=read('base'),read('rl'),read('dppo')
index=[];scores=['固定 1=C4。每格十六分音符，- 延长，0 休止，? 遮盖，英文单引号高八度，逗号低八度。每四格分组，非原小节。']
manifest={}
def emit(name,y,d,g,title):
    y,d,g=map(lambda x:np.asarray(x,dtype=int),(y,d,g))
    assert len(y)==len(d)==len(g)
    scores.append(scoreio.write(folder,name,y,d,g))
    (folder/(name+'.wav')).write_bytes(scoreio.synthesize_audio(y,d,g))
    (folder/(name+'.mid')).write_bytes(jp.midi_bytes(y,d,g))
    grid=[];attacks=[]
    for n in ET.parse(folder/(name+'.musicxml')).findall('.//note'):
        v=0
        if n.find('pitch') is not None:
            v=12*(int(n.findtext('pitch/octave'))+1)+{'C':0,'D':2,'E':4,'F':5,'G':7,'A':9,'B':11}[n.findtext('pitch/step')]+int(n.findtext('pitch/alter','0'))
            if n.find("tie[@type='stop']") is None:attacks.append(v)
        grid+=[v]*int(n.findtext('duration'))
    expected=[]
    for x,t,r in zip(y,d,g):expected.extend([0]*r+[max(0,x)]*t)
    assert grid==expected and attacks==y[y>=0].tolist()
    with wave.open(str(folder/(name+'.wav'))) as f:
        assert f.getnframes()==sum(round(x*22050*60/432) for x in list(d)+list(g))
    raw=(folder/(name+'.mid')).read_bytes()
    assert len(raw)==22+int.from_bytes(raw[18:22],'big') and raw[:4]==b'MThd'
    j=22;t=0;ev=[]
    while j<len(raw):
        dt=0
        while True:
            v=raw[j];j+=1;dt=dt*128+(v&127)
            if v<128:break
        t+=dt
        if raw[j]==255:j+=3+raw[j+2]
        else:ev.append((t,*raw[j:j+2]));j+=3
    ref=[];time=0
    for x,n,r in zip(y,d,g):
        time+=int(r)*120
        if x>0:ref.extend([(time,144,x),(time+int(n)*120,128,x)])
        time+=int(n)*120
    assert t==time and ev==ref
    manifest[name]=dict(p=y.tolist(),d=d.tolist(),g=g.tolist(),caption=title)
    index.append(name+'    '+title)

star,d,g=[r[0] for r in jp.parse('1 1 5 5 6 6 5:8 4 4 3 3 2 2 1:8')]
q=star.copy();q[4:6]=-1
index+=['MIRAGE   /   试听与复核','相同编号的 WAV、MIDI 和 MusicXML 为同一段。WAV 的速度为每分钟 108 拍。缺口在音频和五线谱中为等长静默。','', 'A  小星星   ·   第 5、6 个音']
for name,y,label in [('A00',star,'简化原谱'),('A01',q,'两个空位'),('A02',lab.fill('C1',q,d,g,np.array([4,5])),'C1 补入 6、6'),('A03',lab.fill('T1',q,d,g,np.array([4,5])),'T1 补入 5、5')]:
    emit(name,y,d,g,label)
d,g=data[0]['d'],data[0]['g']
index+=['','B  手捧美酒敬先生   ·   江苏上卷 133 号，测试集首曲']
emit('B00',p[0],d,g,'原谱前 24 个起音')
for k in (12,21):
    key='|random|'+str(k)
    mask=masks['mask'+key][0,0].astype(bool)
    order=masks['order'+key][0,0]
    q=np.where(mask,-1,p[0]);emit(f'B{k}_gap',q,d,g,f'遮盖 {k} 个音')
    for m,src in [('C1_one',sup),('C1_steps3',sup),('T1_steps3',sup),('R2full',rl),('R3b_best',dp),('R4b_best',dp)]:
        y=src[m+key][0,0]
        tag=m.split('_')[0]
        z=lab.fill(tag,q,np.array(d),np.array(g),order,schedule='steps3' if m=='C1_steps3' else None)
        np.testing.assert_array_equal(y,z)
        emit(f'B{k}_'+m,y,d,g,f'{m}，补中 {int(((y==p[0])&mask).sum())}/{k}')
index+=['','C  同一节奏下的全遮盖生成，T1 测试首曲']
for i,t in enumerate(['0.7','1.0','1.3']):
    y=np.loadtxt(base/'results'/f'generation_v2_{t}.csv',dtype=int,delimiter=',')[0]
    emit(f'C0{i+1}',y,d,g,'温度 '+t+'，至少 5 半音的跳进 '+str((abs(np.diff(y))>=5).sum())+' 次')
m=masks['mask|random|12'][0].astype(bool)
edges=m[:,1:]|m[:,:-1]
init,best=[dp[f'R3b_{tag}|random|12'][0].astype(int) for tag in ('init','best')]
def correct(x):return (np.sign(np.diff(x))==np.sign(np.diff(p)))&edges
diff=correct(best).sum(1)-correct(init).sum(1)
index+=['','D / E  微调的改善与退步','固定随机遮盖 12 音、trial=0，按 R3b 微调前后答对走向的音对数之差，事后选择最大与最小各一首，并列取测试集靠前者。个案不代表平均水平。']
for key,i in [('D',int(diff.argmax())),('E',int(diff.argmin()))]:
    r=data[i];d,g=r['d'],r['g']
    index+=['',key+'  《'+r['name']+'》  '+r['id']+'    走向命中数变化 '+f'{diff[i]:+d}']
    for j,(y,title) in enumerate([(p[i],'原谱'),(np.where(m[i],-1,p[i]),'缺音'),(init[i],'微调前'),(best[i],'微调后')]):
        if j>=2:title+=f'，受影响音对走向正确 {correct(init if j==2 else best)[i].sum()}/{edges[i].sum()}'
        emit(key+f'0{j}',y,d,g,title)
    for z in np.flatnonzero(correct(init)[i]!=correct(best)[i]):
        def desc(x):return '→'.join(scoreio.number(v) for v in x[i,z:z+2])
        index.append(f'第 {z+1} 至 {z+2} 音    原谱 {desc(p)}    微调前 {desc(init)}    微调后 {desc(best)}')
index+=['','B、D、E 使用配对实验指定的揭开顺序。桌面程序基础候选由左向右补，可能得到不同结果。','民歌来源为《中国民间歌曲集成》江苏卷。https://github.com/m-july/Anthology-of-Chinese-Folk-Songs/releases/tag/v261104']
(folder/'00-试听索引.txt').write_text('\n'.join(index),encoding='utf-8-sig')
(folder/'01-全套简谱.txt').write_text('\n\n'.join(scores),encoding='utf-8-sig')
(folder/'sequences.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=1),encoding='utf8')
print('PASS',len(manifest),'groups');print('\n'.join(index[-18:]))
