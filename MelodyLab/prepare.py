"""Extract the first 24 pitched attacks of each eligible Jiangsu MusicXML score."""
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile
import json, hashlib, random, sys, urllib.request, collections
ROOT=Path(__file__).resolve().parent
URL="https://github.com/m-july/Anthology-of-Chinese-Folk-Songs/releases/download/v261104/ACFS-v261103-scores-jiangsu.zip"
SHA="50ad059f1ba8f2c6d37ee80c4d3c132bfad735d432b4a2bd9835edd9dc9632a0"
def readscore(raw):
    root=ET.fromstring(raw)
    if len(root.findall('part'))!=1: raise ValueError('parts')
    p=[]; d=[]; g=[]; rest=0; div=0
    for m in root.findall('part/measure'):
        div=int(m.findtext('attributes/divisions',str(div)))
        if m.find('backup') is not None or m.find('forward') is not None: raise ValueError('voices')
        for note in m.findall('note'):
            if note.find('grace') is not None:continue
            if note.find('chord') is not None:raise ValueError('chord')
            a=4*int(note.findtext('duration','0'))
            if div<=0 or a%div or not 1<=a//div<=32:raise ValueError('time')
            ticks=a//div
            if note.find('rest') is not None:
                if p:rest+=ticks
                continue
            pitch=note.find('pitch')
            if pitch is None: raise ValueError('pitch')
            x=(int(pitch.findtext('octave'))+1)*12+dict(C=0,D=2,E=4,F=5,G=7,A=9,B=11)[pitch.findtext('step')]+int(pitch.findtext('alter','0'))
            if note.find("tie[@type='stop']") is not None and p and p[-1]==x and not rest:
                d[-1]+=ticks;continue
            if len(p)==24:break
            if not 48<=x<=83:raise ValueError('range')
            p.append(x);d.append(ticks);g.append(rest);rest=0
        if len(p)==24:break
    if len(p)!=24 or len(set(p))<4: raise ValueError('short_or_flat')
    return p,d,g
def encode(p,d,g):
    seq=[]
    for x,n,r in zip(p,d,g):seq.extend([0]*r+[x]+[-1]*(n-1))
    return seq
if __name__=='__main__':
    src=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'jiangsu.zip'
    if not src.exists():urllib.request.urlretrieve(URL,src)
    if hashlib.sha256(src.read_bytes()).hexdigest()!=SHA:raise RuntimeError('Unexpected archive checksum')
    rows=[];seen=set();skip=collections.Counter()
    with ZipFile(src) as z:
        for name in sorted(z.namelist()):
            if not name.endswith('.musicxml'):continue
            try:p,d,g=readscore(z.read(name))
            except ValueError as ex:skip[str(ex)]+=1;continue
            key=tuple(x-p[0] for x in p)
            if key in seen:skip['duplicate']+=1;continue
            seen.add(key)
            song=Path(name)
            rows.append(dict(id=song.parent.name+':'+song.stem.split('_')[0],name=song.stem.split('_',1)[-1],p=p,d=d,g=g,code=encode(p,d,g)))
    random.Random(31415).shuffle(rows)
    n=len(rows)//10
    for i,r in enumerate(rows):r['split']='test' if i<n else 'val' if i<2*n else 'train'
    (ROOT/'data').mkdir(exist_ok=True)
    (ROOT/'data/samples.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf8')
    print('kept',len(rows),'test/val each',n,'skipped',skip)
    print('test examples',[(r['id'],r['name']) for r in rows[:8]])
