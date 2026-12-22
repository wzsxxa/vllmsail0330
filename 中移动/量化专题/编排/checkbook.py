"""Check cached sheet results, navigation, independent comparisons and optional Calc recalc."""
import json,math,os,sys,warnings
from pathlib import Path
from collections import Counter
import openpyxl
warnings.filterwarnings('ignore',category=UserWarning,module='openpyxl')
root=Path(os.environ['Z'])
draft='--preview' in sys.argv
file='test.xlsx'if draft else 'chapter.xlsx'
def ok(q,why):
    if not q:raise RuntimeError(why)
def close(a,b):
    return a==b or (isinstance(a,(int,float)) and isinstance(b,(int,float))and math.isclose(a,b,abs_tol=1e-11,rel_tol=1e-10))
w=openpyxl.load_workbook(root/file)
c=openpyxl.load_workbook(root/file,data_only=True)
if not draft:ok(len(w.sheetnames)==30 and len(w['重点结果']._charts)==2,'worksheet count')
counts=Counter();judges=Counter()
for sh in w:
    sheet=c[sh.title]
    if sh.title!='查阅说明':
        ok(sh.auto_filter.ref and sh.freeze_panes and sh.cell(1,sh.max_column).hyperlink.location=="'查阅说明'!A1",sh.title+' navigation')
    for row in sh:
        for v in row:
            s=sheet[v.coordinate]
            ok(s.data_type!='e',(sh.title,v.coordinate,s.value))
            if v.data_type=='f':
                ok(s.value is not None,(sh.title,v.coordinate,'cached value'))
                counts['formulas']+=1
            if v.hyperlink:
                counts['hyperlinks']+=1
                dest=v.hyperlink.location.split('!')[0].strip("'")
                ok(dest in w.sheetnames,dest)
            if s.value is not None:counts['cells']+=1
ok(counts['hyperlinks']==(len(w.sheetnames)-1)*2,'links')
raw=c['逐轮计时'];tp=c['延迟与吞吐']
for r in range(4,tp.max_row+1):
    a=[list(z)for z in raw.iter_rows(min_row=(r-4)*5+4,max_row=(r-4)*5+8,values_only=True)]
    b=[v.value for v in tp[r]]
    ok(all(x[:5]==b[:5] for x in a)and len(a)==5,'row range')
    for v in a:ok(close(v[7],v[2]*v[4]/v[6]),'workload/time')
    ok(close(b[5],sorted(x[7]for x in a)[2]),'incorrect median')
for r in list(c['任务评分'].values)[3:]:
    ok(r[10]-r[7]==r[8]-r[9],'flip arithmetic')
    ok(close(r[14],(r[7]-r[10])/r[7]) and close(r[11],r[10]/r[6]),'grade')
    ok(r[17]==(r[7]-1)//100-r[7]+r[10],'slack')
for r in list(c['联合判定'].values)[3:]:
    ok(close(r[9],r[8]/r[7]-1),'speed ratio')
    exp='独立对照'if None in r[10:12]else('同时满足'if r[9]>=.2 and max(r[10:12])<.01 else'未同时满足')
    ok(exp==r[12],('label',r))
    judges[exp]+=1
if '四位缓存对照'in c.sheetnames:
    for r in list(c['四位缓存对照'].values)[3:]:
        ok(close(r[9],r[8]/r[7]-1) and close(r[12],r[11]/r[10]-1)and r[14]-r[13]==r[15]-r[16],'cache increment')
    if not draft:ok(c['四位缓存对照'].max_row==15,'both paired estimates')
for r in list(c['复测计时'].values)[3:]:
    ok(close(r[5],r[4]/r[3]-1) and close(r[6],abs(r[5])),'replay')
ok(sum(r[1]for r in list(c['算子复测'].values)[3:])==14353 and c['复测计时'].max_row==2248,'replica counts')
if '--calc'in sys.argv:
    b=openpyxl.load_workbook(root/'lo_xlsx'/file,data_only=True,read_only=True)
    ok(c.sheetnames==b.sheetnames,'cross-platform tabs')
    for tab in c.sheetnames:
        vv=list(c[tab].values);vt=list(b[tab].values)
        ok(len(vv)==len(vt),('row count',tab,len(vv),len(vt)))
        for i,(a,x)in enumerate(zip(vv,vt)):
            for j,v in enumerate(a):
                m=x[j]if j<len(x)else None
                ok(close(v,m),('Calc differs',tab,i+1,j+1,v,m))
    counts['calc_checked']=True
summary=dict(sheets=len(c.sheetnames),rows={s.title:s.max_row-3 for s in c if s.title!='查阅说明'},checks=dict(counts),criteria=dict(judges))
(root/(file+'.check.json')).write_text(json.dumps(summary,ensure_ascii=False,indent=2))
print(summary['sheets'],summary['checks'],summary['criteria'])
