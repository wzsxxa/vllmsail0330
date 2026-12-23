from daily_report import *
import pymupdf,docx,shutil
def squeeze(s):return re.sub(r'\s+','',unicodedata.normalize('NFKC',s))
def verify(out,exp):
 d=pymupdf.open(out/'brief.pdf');doc=docx.Document(out/'brief.docx')
 assert len(d)==len(exp)==len(doc.tables)
 assert not zipfile.ZipFile(out/'brief.docx').testzip()
 n=0; big=''
 for i,(p,c,t)in enumerate(zip(d,exp,doc.tables),1):
    a=squeeze(p.get_text())
    big+=a
    txt=[c['title']]+c.get('body',c.get('notes'))+[c['end'],c['sources']]+c.get('additional',[])
    for u in txt:assert squeeze(u)in a,(i,u)
    if 'body' in c:
        for j,key in enumerate(labels,1):assert squeeze(f'{i}.{j}'+key) in a
    rows=[[cell.text for cell in r.cells]for r in t.rows]
    assert rows==c['tab']['rows']
    cells=sum(rows,[])
    n+=len(cells)
    k=0
    for j in cells:
        k=a.index(squeeze(j),k)+len(squeeze(j))
    rects=p.get_text('blocks')
    assert all(x0>40 and x1<556 and y1<828 for x0,y0,x1,y1,*_ in rects)
    if len(d)>1:assert f'{i}/14'in a
 assert not re.search(r'\d,\d{3}(?:\D|$)|[；：]|词元|键值缓存|�',big)
 assert big.count('Qwen3.8-27B')==1
 print(out,len(d),'pages, cell count and characters',n,len(big))
verify(out,pages)
verify(out/'one',pages[:1])
op=get('operators')
assert sum(int(v['N'])for v in op)==14353 and sum(int(v['timed'])for v in op)==2245 and sum(int(v['changed'])for v in op)==0
assert all(js('vendor')[z]['equal']for z in range(30))
assert [int(v['tokens'])for v in (stored['ref9'],stored['both9'])]==[315904,971366]
assert sum(r['kdiff']for r in js('writecheck'))==2428
assert sum(r['vdiff']for r in js('writecheck'))==0
assert sum(r['n']*4*128 for r in js('writecheck'))==332943360
for k,v in [('both9',72),('n7',36)]:
 a=[r for r in get('retrieval')if r['tag']==k]
 assert sum(int(r['hit'])for r in a)==sum(int(r['count'])for r in a)==v
for s,tt in [(reg,rnames),(longs,lnames)]:
 for t,label in tt:
    for shape0 in s:
        b=qs[t,shape0]
        for tg,qkey in [(b['ref'],'baseline'),(t,'tps')]:
            runs=[r for r in js(tg+'/speed') if (r['b'],r['s'],r['n'])==shape0 and r['repeat']>=0]
            assert len(runs)==5
            assert math.isclose(median(r['b']*r['n']/r['sec'] for r in runs),float(b[qkey]),rel_tol=1e-12)
print('150 pairs matched to raw runs. 42 scores matched to individual predictions.')
