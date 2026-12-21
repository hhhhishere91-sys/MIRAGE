from xml.etree import ElementTree as E
import io,wave,numpy as np
from pathlib import Path
def synthesize_audio(p, d, g, bpm=108, rate=22050):
    unit = rate * 60 / bpm / 4
    parts = []
    for x, n, r in zip(p, d, g):
        if r:
            parts.append(np.zeros(round(unit * r)))
        t = np.arange(round(unit * n)) / rate
        if x < 0:
            parts.append(np.zeros_like(t))
            continue
        a = 2 * np.pi * 440 * 2 ** ((float(x) - 69) / 12) * t
        env = np.minimum(1, t / .008) * np.minimum(1, (t[-1] - t) / .045) * np.exp(-1.25 * t)
        parts.append(env * (np.sin(a) + .30 * np.sin(2 * a) + .11 * np.sin(3 * a)))
    f = io.BytesIO()
    with wave.open(f, "wb") as w:
        w.setparams((1, 2, rate, 0, "NONE", ""))
        w.writeframes((np.concatenate(parts) * 17000).astype("<i2").tobytes())
    return f.getvalue()


def child(el,k,val):
    a=E.SubElement(el,k);a.text=str(val);return a
def number(x):
    if x<0:return '?'
    return '1 #1 2 #2 3 4 #4 5 #5 6 #6 7'.split()[x%12]+("'"*(x//12-5) if x>=60 else ","*(5-x//12))
def write(folder,name,p,d,g):
    score=E.Element('score-partwise',version='3.1')
    child(E.SubElement(score,'work'),'work-title',name)
    child(E.SubElement(E.SubElement(score,'part-list'),'score-part',id='P1'),'part-name','Melody')
    part=E.SubElement(score,'part',id='P1')
    grid=[]
    def event(x,duration):
        remaining=int(duration)
        while remaining:
            if len(grid)%16==0:
                m=E.SubElement(part,'measure',number=str(len(grid)//16+1),implicit='yes')
                if not grid:
                    at=E.SubElement(m,'attributes');child(at,'divisions',4)
                    E.SubElement(E.SubElement(at,'time'),'senza-misura')
                    clef=E.SubElement(at,'clef');child(clef,'sign','G');child(clef,'line',2)
            m=part[-1]
            space=min(16-len(grid)%16,remaining)
            unit=next(k for k in (16,12,8,6,4,3,2,1) if k<=space)
            note=E.SubElement(m,'note')
            if x<0:E.SubElement(note,'rest')
            else:
                pitch=E.SubElement(note,'pitch');pc='C C# D D# E F F# G G# A A# B'.split()[x%12]
                child(pitch,'step',pc[0])
                if len(pc)>1:child(pitch,'alter',1)
                child(pitch,'octave',x//12-1)
            child(note,'duration',unit)
            ties=[]
            if x>=0 and remaining<duration:ties.append('stop')
            if x>=0 and remaining>unit:ties.append('start')
            for k in ties:E.SubElement(note,'tie',type=k)
            child(note,'type',{16:'whole',12:'half',8:'half',6:'quarter',4:'quarter',3:'eighth',2:'eighth',1:'16th'}[unit])
            if unit in (3,6,12):E.SubElement(note,'dot')
            if ties:
                ns=E.SubElement(note,'notations')
                for k in ties:E.SubElement(ns,'tied',type=k)
            if x<0:grid.extend(['?' if x==-1 else '0']*unit)
            else:grid.extend([number(x) if remaining==duration else '-']+['-']*(unit-1))
            remaining-=unit
    for x,n,r in zip(p,d,g):
        if r:event(-2,r)
        event(int(x),n)
    E.indent(score)
    E.ElementTree(score).write(folder/(name+'.musicxml'),encoding='utf-8',xml_declaration=True)
    return name+'\n'+'\n'.join('  |  '.join(' '.join(grid[b:b+4]) for b in range(i,min(i+16,len(grid)),4)) for i in range(0,len(grid),16))
