"""Verify the portable archive offline with Python 3.11+. No hardware access."""
import csv, hashlib, json, math, os, re, subprocess, sys
from pathlib import Path
from xml.etree import ElementTree as ET
from urllib.parse import unquote
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
H = ROOT / '公共环境/推理'
Q = ROOT / '03_模型量化与低精度推理/量化工具'
W = Q.parent / 'Q10_INT4多路解码'

def check(value, description):
    if not value:
        raise ValueError(description)

def read(path):
    return json.loads(path.read_bytes())

def recalc(script, *args):
    proc = subprocess.run([sys.executable, '-I', '-B', str(script), *args],
        cwd=script.parent.parent, env=dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONOPTIMIZE=''),
        check=True, stdout=subprocess.PIPE)
    return proc.stdout

def integrity():
    entries = (ROOT/'MANIFEST.sha256').read_text(encoding='utf8').splitlines()
    for line in entries:
        target, name = line.split('  ', 1)
        path = (ROOT/name).resolve()
        check(path.is_relative_to(ROOT), name)
        with path.open('rb') as f:
            check(hashlib.file_digest(f,'sha256').hexdigest()==target, name)
    print('SHA-256 已核对',len(entries),'个文件',flush=True)
    n=0
    for file in ROOT.rglob('*.md'):
        for path in re.findall(r'\]\(([^()\n]+)\)',file.read_text(encoding='utf8')):
            if '://' in path or path.startswith('#'):continue
            dest = (file.parent/unquote(path.split('#')[0])).resolve()
            check(dest.is_relative_to(ROOT) and dest.exists(), (file,path))
            n+=1
    with ZipFile(ROOT/'实验索引.xlsx') as z:
        for name in z.namelist():
            if name.endswith('.rels'):
                for link in ET.fromstring(z.read(name)):
                    if link.get('Type').endswith('/hyperlink'):
                        dest=(ROOT/unquote(link.get('Target'))).resolve()
                        check(dest.is_relative_to(ROOT) and dest.exists(),dest)
                        n+=1
    print('本地链接已核对',n,'处',flush=True)

def decode():
    sys.path.insert(0,str(W/'final'))
    from int4_lab.summary import compare_speed, accuracy
    raw=W/'raw'
    base=raw/'ref/bf16'
    summary=read(raw/'summary.json')
    for key,name in [('fit4','old/fit4'),('first','new/fast4'),('fast4','final/fast4')]:
        target=summary[key]
        for j,(a,b) in enumerate(zip(compare_speed(base,raw/name,True),target['performance'],strict=True)):
            if key=='fast4':
                old=summary['fit4']['performance'][j]
                a['gain_over_fit4']=a['int4_tps']/old['int4_tps']-1
                a['tpot_reduction_over_fit4']=1-a['int4_tpot_ms']/old['int4_tpot_ms']
            check(a.keys()==b.keys() and all(math.isclose(v,b[k],rel_tol=1e-10,abs_tol=1e-12) for k,v in a.items()),(name,j))
        if key!='fit4':
            check(accuracy(base,raw/name,'ceval')==target['ceval'],name)
    for name in ['checked','finalcheck']:
        rows=[json.loads(s) for s in (raw/'ppu15'/(name+'.jsonl')).read_bytes().splitlines()]
        check(len({(x['m'],x['k'],x['n'])for x in rows})==len(rows)==105,name)
        print(name,len(rows),'种算子形状，最大相对 L2 误差 %.6f'%max(x['relative_l2']for x in rows))
    print('INT4 三种实现的 9 组吞吐及两组配对 C-Eval 已核对')

if __name__=='__main__':
    check(sys.version_info>=(3,11),'需要 Python 3.11 或更新版本')
    integrity()
    result=json.loads(recalc(H/'tools/audit.py','--json'))
    check(result==read(H/'核算结果.json'),'推理复算结果不一致')
    check(result['independent_13']==read(H/'多卡独立对照/核算结果.json'),'多卡对照结果不一致')
    print('推理、并行及桌面任务的主要指标一致',flush=True)
    recalc(Q/'scripts/recompute.py')
    print('量化工具 derived 目录复算一致',flush=True)
    decode()
    print('离线核验通过')
