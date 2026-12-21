import os,sys,random,json,ctypes,tempfile,traceback,threading
os.environ['OPENBLAS_NUM_THREADS']='1'
import tkinter as tk
from tkinter import ttk,messagebox,filedialog
from pathlib import Path
import numpy as np
from profile_store import Profile
import inference as lab,notation as jp,scoreio
import winsound

INK='#172d40';TEAL='#006b63';EMBER='#b25024';BG='#eef3f5';GRAY='#536879';WHITE='#ffffff'
MODELS={'C1':'CNN · 一次补音','C1-3':'CNN · 三音逐步','T1':'Transformer · 三音逐步','R1b':'逐音 PPO','R2full':'三音 PPO','R2A':'PPO · 音高奖励','R2Pc':'PPO · 音高与走向','R2Cnn':'CNN · 三音 PPO','R3b':'分层去噪 PPO','R4b':'分块直接 PPO'}
STAR='1 1 5 5 | 6 6 5:8 | 4 4 3 3 | 2 2 1:8'
SONGS={'小星星':STAR,'手捧美酒敬先生':None,'欢乐颂':'3 3 4 5 | 5 4 3 2 | 1 1 2 3 | 3:6 2:2 2:8','两只老虎':"1 2 3 1 | 1 2 3 1 | 3 4 5:8 | 3 4 5:8 | 5:2 6:2 5:2 4:2 3 1 | 5:2 6:2 5:2 4:2 3 1 | 1 5, 1:8 | 1 5, 1:8"}
def bar(parent,bg=WHITE,pad=0):
    t=tk.Frame(parent,bg=bg);t.pack(fill='x',padx=pad,pady=3);return t
def label(f,t,size=10,c=INK,b=False,**kw):
    return tk.Label(f,text=t,fg=c,bg=f['bg'],font=('Microsoft YaHei UI',size,'bold' if b else 'normal'),**kw)
def button(f,t,fn,c=INK,side='left'):
    w=tk.Button(f,text=t,command=fn,fg=WHITE,bg=c,font=('Microsoft YaHei UI',10),relief='flat',bd=0,padx=10,pady=5,cursor='hand2',activebackground=GRAY,activeforeground=WHITE)
    w.pack(side=side,padx=3,pady=2);return w
def combo(f,vals,width,ix=0):
    w=ttk.Combobox(f,values=vals,width=width,state='readonly',font=('Microsoft YaHei UI',10))
    w.current(ix);w.pack(side='left',padx=5,ipady=3);return w
def parse(text):return tuple(x[0] for x in jp.parse(text))
def stop():winsound.PlaySound(None,0)
class App:
    def __init__(self,root,folder=None):
        self.root=root;self.profile=Profile(folder)
        self.pool=[];self.original=None;self.ref=None;self.pair=None;self.pick=0
        self.pref=tk.BooleanVar(value=False)
        root.title('MIRAGE   /   旋律的扰动与重建')
        root.configure(bg=BG);root.tk.call('tk','scaling',1.32)
        root.geometry('1100x'+str(min(804,max(630,root.winfo_screenheight()-100))))
        root.minsize(970,610)
        head=bar(root,INK)
        label(head,'MIRAGE',19,WHITE,True).pack(side='left',padx=18,pady=9)
        label(head,'旋律的扰动与重建',12,'#a2e3d5').pack(side='left')
        button(head,'停止播放',stop,GRAY,'right')
        label(head,'本机推理   /   江苏民歌',9,WHITE).pack(side='right',padx=15)
        panel=bar(root,WHITE,14)
        f=bar(panel,WHITE,10)
        label(f,'示例',10,GRAY).pack(side='left')
        self.song=combo(f,list(SONGS),16);self.song.bind('<<ComboboxSelected>>',self.load)
        self.model=combo(f,[k+'   '+v for k,v in MODELS.items()],27)
        self.model.bind('<<ComboboxSelected>>',lambda e:self.run())
        label(f,'速度').pack(side='left')
        self.bpm=tk.Spinbox(f,from_=45,to=200,width=4,font=('Consolas',12));self.bpm.delete(0,'end');self.bpm.insert(0,'108');self.bpm.pack(side='left',padx=4)
        label(f,'温度').pack(side='left')
        self.temp=combo(f,['0.7','1.0','1.3'],4,1)
        label(f,'种子').pack(side='left')
        self.seed=tk.Spinbox(f,from_=0,to=999999,width=6,font=('Consolas',12));self.seed.delete(0,'end');self.seed.insert(0,'42');self.seed.pack(side='left',padx=4)
        button(f,'生成与重建',self.run,TEAL,'right')
        self.entry=tk.Entry(panel,bg='#f1f6f7',fg=INK,relief='flat',font=('Consolas',14))
        self.entry.pack(fill='x',padx=12,ipady=7);self.entry.bind('<Return>',lambda e:self.run())
        f=bar(panel,WHITE,10)
        label(f,"1=C4   空格分音   ? 缺音   0 休止   5:8 两拍   3:2 半拍   1' 高八度   5, 低八度",9,GRAY).pack(side='left')
        button(f,'仅留节奏',lambda:self.mask(100),GRAY,'right')
        button(f,'随机遮盖',self.mask,INK,'right')
        self.ratio=combo(f,['25%','50%','75%','87.5%'],6,1)
        button(f,'还原原谱',self.restore,GRAY,'right')
        self.status=label(root,'',10,TEAL,True)
        self.status.pack(anchor='w',padx=16)
        self.tabs=ttk.Notebook(root);self.tabs.pack(fill='both',expand=True,padx=14,pady=6)
        style=ttk.Style();style.configure('TNotebook.Tab',font=('Microsoft YaHei UI',10,'bold'),padding=(14,6))
        results=tk.Frame(self.tabs,bg=WHITE);prefs=tk.Frame(self.tabs,bg=WHITE)
        self.tabs.add(results,text='旋律对照');self.tabs.add(prefs,text='A/B 试听与偏好')
        self.charts=[]
        for i,(name,c) in enumerate([('原谱',INK),('缺音',EMBER),('重建',TEAL)]):
            f=tk.Frame(results,bg=WHITE);f.pack(fill='both',expand=True,padx=10,pady=3)
            rail=tk.Frame(f,bg=WHITE);rail.pack(side='left',padx=6)
            label(rail,name,11,c,True).pack()
            button(rail,'▶ 试听',lambda j=i:self.play(self.row(j)),c,'top')
            button(f,'导出',lambda j=i:self.save(j),GRAY,'right')
            cv=tk.Canvas(f,height=54,bg=WHITE,highlightthickness=0)
            cv.pack(side='left',fill='both',expand=True,padx=10);cv.bind('<Configure>',lambda e:self.draw());self.charts.append(cv)
        f=bar(results,WHITE,10)
        label(f,'试听版本',10,GRAY).pack(side='left')
        self.list=combo(f,['默认'],15);self.list.bind('<<ComboboxSelected>>',self.pick_manual)
        self.output=tk.StringVar()
        tk.Entry(f,textvariable=self.output,state='readonly',readonlybackground=BG,relief='flat',font=('Consolas',12)).pack(side='left',fill='x',expand=True,padx=4,ipady=6)
        button(f,'复制简谱',self.copy,TEAL,'right')
        f=bar(prefs,WHITE,16)
        label(f,'同一处缺音，你更喜欢哪种补法？',13,INK,True).pack(side='left',pady=8)
        tk.Checkbutton(f,text='按我的偏好选曲',variable=self.pref,command=self.select,bg=WHITE,font=('Microsoft YaHei UI',11)).pack(side='right')
        self.ab=[]
        for j,l in enumerate('AB'):
            f=bar(prefs,BG,16)
            button(f,'▶ 试听 '+l,lambda i=j:self.play(self.pool[self.pair[i]] if self.pair else None),[TEAL,INK][j])
            a=label(f,'',11,INK,wraplength=670,justify='left');a.pack(side='left',padx=6,pady=12);self.ab.append(a)
            button(f,'更喜欢 '+l,lambda i=j:self.vote(i),[TEAL,INK][j],'right')
        f=bar(prefs,WHITE,16)
        button(f,'无偏好，换一对',self.shuffle)
        button(f,'撤销上一次',self.undo,GRAY)
        button(f,'清空记录',self.reset,EMBER)
        button(f,'试听所选',lambda:self.play(self.row(2)),TEAL,'right')
        self.info=label(prefs,'',10,TEAL,True);self.info.pack(anchor='w',padx=16,pady=8)
        label(prefs,'每次选择只保存六项音乐特征的差值。关闭个性化回到基础候选，历史选择保留在这台电脑上。',10,GRAY).pack(anchor='w',padx=16)
        label(root,'横轴为起音顺序，色块标出待补位置。训练长度为 24 音，短句直接推理，长句分段处理。温度只影响随机候选。',9,GRAY).pack(anchor='w',padx=14,pady=(0,6))
        self.load()
    def set_input(self,p,d,g):
        self.entry.delete(0,'end');self.entry.insert(0,jp.to_jianpu(p,d,g))
    def load(self,event=None):
        s=SONGS[self.song.get()]
        if s:p,d,g=parse(s)
        else:
            r=json.loads((lab.ROOT/'song.json').read_text());p,d,g=[np.array(r[k]) for k in ('p','d','g')]
        self.ref=(p,d,g);q=p.copy();q[[4,5]]=-1
        self.set_input(q,d,g);self.run()
    def matches(self,p,d,g):
        if self.ref is None:return False
        a,b,c=self.ref
        return np.array_equal(b,d) and np.array_equal(c,g) and np.all((p<0)|(p==a))
    def restore(self):
        if self.ref is not None:self.set_input(*self.ref);self.run()
    def mask(self,amount=None):
        p,d,g=parse(self.entry.get())
        if amount is None:amount=float(self.ratio.get()[:-1])
        if (p>=0).all():self.ref=(p.copy(),d,g)
        if self.matches(p,d,g):p=self.ref[0].copy()
        p[np.random.default_rng(self.number()).permutation(len(p))[:max(1,round(len(p)*amount/100))]]=-1
        self.set_input(p,d,g);self.run()
    def number(self):
        seed=int(self.seed.get())
        if not 0<=seed<=999999:raise ValueError('种子范围为 0 至 999999。')
        return seed
    def run(self):
        stop()
        p,d,g=parse(self.entry.get())
        name=list(MODELS)[self.model.current()]
        seed=self.number()
        if (p>=0).all():
            self.ref=(p.copy(),d,g);pool=[p.copy()]
        else:
            pool=lab.candidates(name.split('-')[0],p,d,g,seed,float(self.temp.get()),'steps3' if '-' in name else None)
        self.original=self.ref[0] if self.matches(p,d,g) else None
        self.pool=pool;self.p=p;self.d=d;self.g=g;self.name=name
        self.list['values']=['基础候选' if not i else f'候选 {i+1}' for i in range(len(pool))]
        self.shuffle();self.select()
    def row(self,i):return [self.original,self.p,self.pool[self.pick]][i]
    def shuffle(self):
        self.pair=random.sample(range(len(self.pool)),2) if len(self.pool)>1 else None
        for i,w in enumerate(self.ab):
            w.config(text=jp.to_jianpu(self.pool[self.pair[i]],self.d,self.g) if self.pair else '请增加缺音数量以获得不同候选。')
    def vote(self,i):
        if self.pair:
            self.profile.vote(self.pool[self.pair[i]],self.pool[self.pair[1-i]])
            self.pref.set(True);self.select();self.shuffle()
    def undo(self):self.profile.undo();self.select()
    def reset(self):
        if messagebox.askyesno('清空记录','删除本机的所有偏好记录？'):
            self.profile.change([]);self.pref.set(False);self.select()
    def select(self):
        self.list.current(self.profile.select(self.pool) if self.pref.get() else 0);self.pick_manual()
    def pick_manual(self,event=None):
        self.pick=self.list.current()
        self.info.config(text=f'已保存 {len(self.profile.history)} 次选择    ·    当前版本 {self.pick+1} / {len(self.pool)}')
        m=self.p<0
        t=f'{self.name}     {len(m)} 个音   /   {int(m.sum())} 个缺音     ·     版本 {self.pick+1} / {len(self.pool)}'
        if self.original is not None and m.any():t+=f'     ·     恢复原音 {int((self.row(2)[m]==self.original[m]).sum())} / {int(m.sum())}'
        if not m.any():t+='     ·     已载入完整旋律，点击随机遮盖或仅留节奏'
        self.status.config(text=t);self.output.set(jp.to_jianpu(self.row(2),self.d,self.g));self.draw()
    def draw(self):
        if not self.pool:return
        pitches=np.concatenate([self.row(i) for i in range(3) if self.row(i) is not None]);hi=pitches.max();lo=pitches[pitches>0].min()
        for i,cv in enumerate(self.charts):
            seq=self.row(i);cv.delete('all');w=cv.winfo_width();h=cv.winfo_height()
            if seq is None:cv.create_text(w/2,h/2,text='自定义缺音没有原谱可供比较',fill=GRAY);continue
            dx=(w-16)/len(seq);color=[INK,EMBER,TEAL][i];last=None
            for j,x in enumerate(seq):
                u=8+(j+.5)*dx;v=10+(hi-x)*(h-39)/max(hi-lo,4)
                if self.p[j]<0:cv.create_rectangle(u-dx/2,0,u+dx/2,h,outline='',fill=['#f0f5f9','#fff0e7','#e3f5ef'][i])
                if x<0:cv.create_text(u,h*.42,text='?',fill=color);last=None;continue
                if last:cv.create_line(*last,u,v,width=2,fill=color)
                cv.create_oval(u-3,v-3,u+3,v+3,fill=color,outline='');last=(u,v)
                if dx>21:cv.create_text(u,h-11,text=jp.notes([x]),fill=color,font=('Consolas',9))
    def copy(self):
        self.root.clipboard_clear();self.root.clipboard_append(self.output.get())
    def tempo(self):
        bpm=int(self.bpm.get())
        if not 45<=bpm<=200:raise ValueError('速度范围为 45 至 200。')
        return bpm
    def play(self,seq):
        if seq is None:return
        stop();data=scoreio.synthesize_audio(seq,self.d,self.g,self.tempo())
        threading.Thread(target=winsound.PlaySound,args=(data,winsound.SND_MEMORY|winsound.SND_NODEFAULT),daemon=True).start()
    def save(self,i):
        seq=self.row(i)
        if seq is None:return
        f=filedialog.asksaveasfilename(initialfile=['original','input','MIRAGE'][i],defaultextension='.wav',filetypes=[('WAV 音频','*.wav'),('MIDI','*.mid'),('MusicXML','*.musicxml')])
        if f:export(Path(f),seq,self.d,self.g,self.tempo())
def export(f,p,d,g,bpm):
    if f.suffix.lower()=='.musicxml':scoreio.write(f.parent,f.stem,p,d,g)
    elif f.suffix.lower()=='.mid':f.write_bytes(jp.midi_bytes(p,d,g,bpm))
    else:f.write_bytes(scoreio.synthesize_audio(p,d,g,bpm))

def test(root,folder):
    app=App(root,folder);root.update()
    assert np.array_equal(app.row(2),app.original)
    checks=json.loads((lab.ROOT/'checks.json').read_text())
    for j,k in enumerate(MODELS):
        app.model.current(j);app.run()
        if k in checks:assert app.row(2).tolist()==checks[k]['star']
        app.song.current(1);app.load();app.mask(50)
        for y in app.pool:assert (y[app.p>=0]==app.p[app.p>=0]).all()
        app.song.current(0);app.load()
    app.model.current(0);app.mask(100);app.vote(0);app.vote(1)
    w=app.profile.weights.copy()
    app.profile=Profile(folder);app.vote(1);app.undo()
    assert len(app.profile.history)==2 and np.allclose(w,app.profile.weights)
    app.pref.set(False);app.select();assert app.pick==0
    for ext in ['.wav','.mid','.musicxml']:
        f=Path(folder)/('测试'+ext);export(f,app.row(2),app.d,app.g,108);assert f.stat().st_size>100
    app.entry.delete(0,'end');app.entry.insert(0,'1 ? 3:2 0:2 5 '*10);app.run()
    assert len(app.row(2))==40 and all(app.row(2)>0)
    app.entry.delete(0,'end');app.entry.insert(0,'? 1');app.run()
    assert len(app.row(2))==2
    return 'PASS 9 weights, star, folk, 2/14/24/40 notes, preference reload+undo, WAV/MIDI/MusicXML'
if __name__=='__main__':
    try:ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:pass
    if '--selftest' in sys.argv:
        try:
            root=tk.Tk();root.withdraw()
            with tempfile.TemporaryDirectory() as tmp:msg=test(root,tmp)
            root.destroy()
        except Exception:msg=traceback.format_exc()
        Path(sys.argv[-1]).write_text(msg,encoding='utf8')
        sys.exit(0 if msg.startswith('PASS') else 1)
    root=tk.Tk()
    root.report_callback_exception=lambda typ,val,tb:messagebox.showerror('请检查输入',str(val))
    try:app=App(root)
    except Exception as e:messagebox.showerror('无法启动',str(e));raise
    root.mainloop()
