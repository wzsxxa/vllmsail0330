"""Read back the Word tables. Recalculate selected data cells without importing page code."""
from pathlib import Path
from xml.etree import ElementTree as ET
from statistics import median
from collections import Counter
import csv,re,os,sys,json,zipfile,math
here=Path(__file__).resolve().parent
exp=here.parent/'实验'
raw=exp/'results'
z=Path(os.environ['Z'])
draft='--draft'in sys.argv
archive=exp/('preview'if draft else'derived')
def need(ok,msg):
    if not ok:raise ValueError(msg)
def get(f):return json.loads((raw/f).read_text())
def records(f):return [json.loads(x)for x in (raw/f).read_text().splitlines()if x.startswith('{')]
def derive(name):
    with (archive/(name+'.csv')).open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
W='{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
with zipfile.ZipFile(z/('chapter.docx'if draft else'chapter.editable.docx'))as f:
    xml=ET.fromstring(f.read('word/document.xml'))
def text(n):return ''.join(v.text or ''for v in n.iter(W+'t'))
word=[[[text(c)for c in r.findall(W+'tc')]for r in t.findall(W+'tr')]for t in xml.iter(W+'tbl')]
need(len(word)==49,'Word tables')
doc=next((z/'manuscript').glob('*.md')).read_text()
groups=re.findall(r'(?:^\| .*?\|\n(?:^\|.*?\|\n)+)',doc,re.M)
need(len(groups)==len(word),('Markdown tables',len(groups)))
def normalize(v):
    v=v.replace(chr(92)+'|','|').replace('<br>','')
    v=re.sub(r'\[([^\]]+)\]\(#p[0-9]+\)',r'\1',v)
    return re.sub(r'\s+','',v)
total=0
for no,(chunk,t)in enumerate(zip(groups,word),1):
    lines=chunk.splitlines()
    lines.pop(1)
    need(len(lines)==len(t),('rows',no))
    for i,(v,r) in enumerate(zip(lines,t)):
        cells=[normalize(f)for f in re.split(r'(?<!\\)\|',v)[1:-1]]
        need(cells==[normalize(q)for q in r],('Word vs Markdown',no,i+1,cells,r))
        total+=len(r)
by=Counter()
def test(t,row,first,*items):
    actual=word[t-1][row]
    for i,u in enumerate(items,first):
        need(actual[i]==str(u),('printed value',t,row,i+1,actual[i],u))
        need(str(u)in doc,('Markdown missing',t,row,u))
        by[t]+=1
def pct(x,n=2):return f'{x*100:.{n}f}%'
def score(t,b,ds):
    x=records(t+'/'+ds+'.jsonl');y=records(b+'/'+ds+'.jsonl')
    need(len(x)==len(y)==(1346 if ds=='ceval'else 1319),'paired questions')
    need(all(i['prompt']==j['prompt']and i['gold']==j['gold']for i,j in zip(x,y)),'matching')
    a=sum(i['hit']for i in x);d=sum(j['hit']for j in y)
    c=sum(i['hit']and not j['hit'] for i,j in zip(x,y))
    return a,c,c+d-a,(d-a)/d
def workload(t,m=128,b=1,n=128):
    x=[q for q in records(t+'/speed.jsonl')if q['repeat']>=0 and(q['b'],q['s'],q['n'])==(b,m,n)]
    need(len(x)==5,('workload',t,b,m,n))
    return x
def rate(t,m=128,b=1,n=128):return median(b*n/q['sec']for q in workload(t,m,b,n))
def timing(t,b,k):return median(a[k] for r in workload(t,b=b) for a in r['rows'])
def gain(t,b,n=1):return rate(t,b=n)/rate(b,b=n)-1
c=get('codebook.json');h=[0]*16
for r in records('bins.jsonl'):
    if r['tr']=='rht'and r['mode']=='lm':h=[x+y for x,y in zip(h,r['count'])]
need(sum(h)==268435456,'K observations')
for i in range(8,16):test(27,i-7,0,i,f'{(c[i-1]+c[i])/2:.5f}',f'{(c[i]+c[i+1])/2:.5f}'if i<15 else'无上界',f'{c[i]:.5f}',pct((h[i]+h[15-i])/sum(h),3))
for i,(s,e)in enumerate(((0,128),(128,130),(130,258),(258,260),(260,262)),1):test(32,i,0,f'[{s}, {e})',f'{e-s} B')
for i,n in enumerate([128,512,2048,4096],1):
    obs=[r for r in records('fastverify.jsonl')if r.get('n')==n and 'paired'in r]
    a,b=(median(median(x[k+'_samples']) for x in obs)for k in ['stock','paired'])
    test(34,i,0,f'{n:,}',f'{a:.2f}',f'{b:.2f}',pct(1-b/a,1),len(obs))
capacity=get('ref10/startup.json')['tokens']
for j,t in enumerate(['ref10','q810','q410','rot10','joint10'],1):
    r=get(t+'/startup.json')
    test(35,j,1,f'{r["kv_gib"]:.2f}',f'{r["block"]:,}',f'{r["tokens"]:,}',f'{r["tokens"]/capacity:.2f}×')
for j,t in enumerate(['ref10','rot10','q810','joint10','q410','mix10'],1):
    test(39,j,1,f'{rate(t):.2f}',pct(gain(t,'ref10')),f'{rate(t,b=8):.2f}',pct(gain(t,'ref10',8)),score(t,'ref10','ceval')[0])
for j,t in enumerate(['db','d8','d4'],1):
    meta=get(('d8'if t=='db'else t)+'/conversion.json')['records']
    size=sum(2*r['n']*r['k']if t=='db'else r['code']+r['scale']for r in meta)/(2**30)
    test(40,j,1,f'{size:.3f}',f'{rate(t):.2f}',pct(gain(t,'db')),f'{rate(t,b=8):.2f}',f'{score(t,"db","ceval")[0]} / 1346')
for j,(b,m,n)in enumerate([(1,128,128),(1,512,128),(1,2048,64),(4,128,128),(8,128,128),(1,128,512)],1):
    a,c=[rate(t,m,b,n)for t in ('ref10','ref10b')]
    test(41,j,0,b,f'{m:,}',n,f'{a:.3f}',f'{c:.3f}',pct(c/a-1,3))
for j,(t,b) in enumerate([('xl2','xl0'),('xlboth','xlbase'),('xltune','xlref4'),('xlt3','xlb3'),('gxl15','gref15'),('gxl9','gref9')],1):
    vals=[]
    for m in (8192,16384,32768):
        a,c=rate(t,m,1,64),rate(b,m,1,64);vals.append(pct(a/c-1))
    test(42,j,1,*vals,f'{c:.3f}',f'{a:.3f}')
v=records('vendor.jsonl')
need(len(v)==30 and sum(r['m']*r['n']for r in v)==4927258624 and all(r['equal']for r in v),'BF16 elements')
for j,r in enumerate([r for r in v if r['m']==32768],1):
    a,b=[median(r[k+'_samples'])/1000 for k in ('fused','native')]
    test(43,j,1,f'{a:.2f}',f'{b:.2f}',pct(1-b/a),f'{4*r["m"]*r["n"]/2**30:.3f}')
j=0
for b in [1,4,8]:
    for t,name in [('ref9','基线'),('both9','联合读写')]:
        j+=1
        test(44,j,0,b,name,f'{timing(t,b,"ttft"):.1f}',f'{timing(t,b,"tpot"):.2f}',f'{timing(t,b,"e2e")/1e3:.3f}',f'{rate(t,b=b):.2f}')
for j,t in enumerate(['q810','q410','mix10','rot10','joint10','ref10b'],1):
    a,c,l,loss=score(t,'ref10','ceval');test(45,j,1,c,l,a,pct(a/1346),pct(loss,3))
for j,t in enumerate(['base','a8','w4','mix','rot','joint','adapt2'],1):
    a,c,l,loss=score(t,'base','gsm');v=records(t+'/gsm.jsonl')
    test(46,j,1,a,c,l,sum(y['pred']is None for y in v),sum(y['stop']=='length'for y in v),pct(loss,3))
solo=derive('single');need(len(solo)==6,'serial scores')
for j,r in enumerate(solo,1):test(47,j,2,r['batch_correct'],r['after'],r['corrected'],r['broken'],pct(float(r['loss']),3))
key=derive('qualification');j=0
for t in ['q810','q410','mix10','fit4','fit2','w4kv2','rot10','joint10','rep8','adkv13','f7','both9']:
    q=sorted((r for r in key if r['tag']==t and r['input']==r['output']=='128'),key=lambda r:int(r['B']))
    if draft and (not q or not q[0]['gsm']):continue
    need(len(q)==3 and len({r['ref']for r in q})==1,('comparison',t))
    j+=1
    test(48,j,1,pct(float(q[0]['ceval']),3),pct(float(q[0]['gsm']),3),*[pct(gain(t,r['ref'],int(r['B'])))for r in q],str(sum(r['judgement']=='同时满足'for r in q))+' / 3')
need(j+1==len(word[47]),'table 48 rows')
result=dict(word_and_markdown={'tables':len(word),'cells':total},independent_check={'cells':sum(by.values()),'by_table':dict(by)},draft=draft)
(z/'cells.check.json').write_text(json.dumps(result,indent=2))
print('Verified',total,'table cells in both formats and independently checked',sum(by.values()),'cells across',len(by),'tables')
