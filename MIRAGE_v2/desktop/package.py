from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib,shutil,json
root=Path(__file__).resolve().parents[1]
release=root/'release'
desk=root/'desktop'
shutil.copyfile(desk/'README.md',release/'使用说明.md')
(release/'先读我.txt').write_text('MIRAGE  |  Windows 64 位离线版\n\n解压后双击 MIRAGE.exe 即可。默认《小星星》对比原谱、缺音和重建。切换 C1 与 T1，比较空位填入的 6、6 和 5、5。\n\n原谱输入可用“随机遮盖”生成缺口。自定义简谱可用 ? 标记。切换到 A/B 试听与偏好，先试听，再选择。\n\n详细说明见使用说明.md。',encoding='utf-8-sig')
def write(z,folder,pattern,base):
    for p in sorted(folder.glob(pattern)):
        if p.is_file() and '__pycache__' not in p.parts:z.write(p,base+'/'+p.relative_to(folder).as_posix())
for app in [True,False]:
    dest=release/('MIRAGE-Windows.zip' if app else 'MIRAGE-研究附件.zip')
    with ZipFile(dest,'w',ZIP_DEFLATED,compresslevel=6) as z:
        if app:
            for file in ['MIRAGE.exe','先读我.txt','使用说明.md']:z.write(release/file,'MIRAGE/'+file)
            for name in ['studio.py','inference.py','profile_store.py','ranking.py','notation.py','scoreio.py','README.md','checks.json','song.json','preference_stats.json']:
                z.write(desk/name,'MIRAGE/desktop/'+name)
            write(z,desk/'weights','*','MIRAGE/desktop/weights')
        else:
            z.writestr('说明.txt','本包供课程核验，不含 EXE。先看 MIRAGE_v2/release/乐谱与音频/00-试听索引.txt。实验采用修复后的 R1b、R2full、R3b、R4b。训练见 RUNS.md，实验讨论见 REPORT_v2.md，软件说明见 desktop/README.md。研究快照记录的旧软件限制已由 desktop/studio.py 更新。PyTorch 训练环境为 Python 3.10、NumPy 1.26.4、torch 2.11.0。执行复现会更新结果，请另复制后运行。个人偏好记录未随包分发。'.encode('utf-8-sig'))
            for pat in ['*.py','RUNS.md','REPORT_v2.md','config.json','figures/*.svg','tests/test_padding.py','desktop/*.py','desktop/*.json','desktop/README.md','desktop/weights/*','app/model_registry.py','app/preference_stats.json','checkpoints/*_best.pt','checkpoints/R*b_seed2026_init.pt','checkpoints/R*b_seed2026_last.pt']:
                for f in root.glob(pat):
                    if f.name.startswith(('R1_','R2_','R3_','R4_','build_report','freeze_manifest')):continue
                    z.write(f,'MIRAGE_v2/'+f.relative_to(root).as_posix())
            for f in (root/'results').iterdir():
                if f.name.startswith(('eval_base_full','eval_rl_full','eval_dppo_full','eval_new_paired','eval_seed','seed_summary','reward_ablation','model_cost','generation','preference.json','R1b_','R2Cnn_','R2A_','R2Pc_','R2full_','R3b_','R4b_','C1_','T1_','training_summary')):
                    z.write(f,'MIRAGE_v2/results/'+f.name)
            for f in ['data/samples.jsonl','model.npz','engine.py','prepare.py','results/trials.csv','results/contour.csv','results/summary.json']:
                z.write(root.parent/'MelodyLab'/f,'MelodyLab/'+f)
            write(z,release/'乐谱与音频','*','MIRAGE_v2/release/乐谱与音频')
    with ZipFile(dest) as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        assert not any('preference_weights' in n or 'choices.json' in n for n in z.namelist())
        if not app:assert all(sum(n.endswith('.'+e) for n in z.namelist())==30 for e in ['mid','wav','musicxml'])
        print(dest.name,len(z.namelist()),dest.stat().st_size)
(release/'SHA256.txt').write_text('\n'.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name for p in sorted(release.iterdir()) if p.suffix in ('.exe','.zip')),encoding='utf8')
