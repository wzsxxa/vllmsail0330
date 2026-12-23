import json,os,re,csv,zipfile,math,sys,statistics as st,collections,itertools
from pathlib import Path
import pymupdf as pdf
from docx import Document
from lxml import etree as et
from docx.oxml.ns import qn
from where import norm
base=Path(os.environ['ROOT'])/'实验'
def csvs(key):
    with (base/'derived'/(key+'.csv')).open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def raw(key):
    return [json.loads(l)for l in (base/'results'/(key+'.jsonl')).read_text().splitlines() if l.startswith('{')]
def obj(key):return json.loads((base/'results'/(key+'.json')).read_text())
def agg(tag):
    return [x for x in csvs('qualification') if x['tag']==tag]
def quick(t):
    return [x for x in agg(t) if x['input']==x['output']=='128']
def rates(t,load):
    return sorted([load[0]*load[2]/v['sec']for v in raw(t+'/speed') if (v['b'],v['s'],v['n'])==load and v['repeat']>=0])
def asrate(v,n=2):return f'{float(v):.{n}%}'
def tagscore(tag,ds='ceval'):
    return next(v for v in csvs('score') if v['dataset']==ds and v['tag']==tag)
def filtered(tms,datum):return next(i for i in tms if all(i[k]==v for k,v in datum.items()))
finaltags=['q810','rot10','joint10','q410','g32','mix10','aware','fit4','fit2','w4kv2','adapt','adapt2','rep8','adkv13','f7','both9']
if __name__=='__main__':
 root=Path(sys.argv[1])
 di=json.loads((root/'inspect.json').read_text());items=di['items'];assert not di['missing']
 pdfdoc=pdf.open(root/'chapter.pdf');s=norm(''.join(p.get_text()for p in pdfdoc))
 word=Document(root/'chapter.docx')
 body=word._element
 doc=''.join(x.text or ''for x in body.iter() if x.tag in [qn('w:t'),qn('m:t')])
 pp=[i for i in items if i['kind']=='p']
 assert not [a['text']for a in pp if len(a['printed'])<30]
 assert not any(i in doc for i in ['词元','键值缓存','基线','后续计划','下一步','[[',']]','�','σ_{','逐词解码','线性 Attention','预填充','；','：'])
 print('modelmentions',re.findall('Qwen[^ ]+',doc))
 assert len(re.findall('Qwen',doc))==2 and len([p for p in pdfdoc if 'Qwen'in p.get_text()])==1
 assert not re.findall(r'\d[,，]\d{3}\b',doc)
 for i in [s,doc,Path('graphs.json').read_text(),Path('extra.json').read_text()]:
    assert not re.search(r'\d,\d{3}',i)
 assert len(body.xpath('.//m:oMath'))==26 and len(word.tables)==52 and len(word.inline_shapes)==28
 anchors={e.get(qn('w:name'))for e in body.xpath('.//w:bookmarkStart')}
 jump=body.xpath('.//w:hyperlink')
 assert all(e.get(qn('w:anchor'))in anchors for e in jump)
 assert len(anchors)==len(body.xpath('.//w:bookmarkEnd'))
 lks=[(p.number+1,l) for p in pdfdoc for l in p.get_links()]
 assert all(l['kind']==1 and 0<=l['page']<len(pdfdoc) for _,l in lks)
 targets={i['key']:i['p']for i in items if i['label']}
 expected=[targets[k] for i in items for k in re.findall(r'\[\[(\w+)\]\]',i['text'])]
 real=[l['page']+1 for page,l in lks]
 print('jumps',len(jump),len(expected),len(real),'pdf extra wraps',collections.Counter(real)-collections.Counter(expected))
 assert len(jump)==len(expected)
 assert not (collections.Counter(expected)-collections.Counter(real))
 assert len(pdfdoc)==70 and len(pdfdoc.get_toc())==63
 assert all(re.search(r'第\s*'+str(n+1)+r'\s*页\s*$',p.get_text())for n,p in enumerate(pdfdoc))
 for i,p in enumerate(pdfdoc):
    for b in p.get_text('dict',flags=0)['blocks']:
        for l in b['lines']:
            for sp in l['spans']:
                assert sp['color']==0 and not any(k in sp['text']for k in '¿�')
                x,y,x1,y1=sp['bbox']
                assert x>=58 and x1<=550 and y>=49 and y1<=827,(i+1,sp['text'],sp['bbox'])
    assert sum(1 for t in [a for a in items if a['kind']=='F']if t['p']==i+1)==len(p.get_image_info()),i
 tables=[i for i in items if i['kind']=='T']
 docs={};bad=[];counts=collections.Counter()
 for t,r in zip(tables,word.tables):
    rows=[[c.text for c in z.cells]for z in r.rows]
    assert len(rows)==len(t['rows'])
    docs[t['key']]=rows
    page=norm(pdfdoc[t['p']-1].get_text())
    for i,(a,b)in enumerate(zip(t['rows'],rows)):
        assert len(a)==len(b)
        for j,(u,v)in enumerate(zip(a,b)):
            assert norm(u)==norm(v),(t['key'],i,j,u,v)
            assert norm(v)in page,(t['key'],t['p'],i,j,v)
 print('table read back OK',len(docs),'cells',sum(len(r)for t in docs.values() for r in t))
 def check(k,i,j,*s):
    for p,v in enumerate(s,j):
        e=docs[k][i][p];counts[k]+=1
        if norm(e).strip('+')!=norm(str(v)).strip('+'):bad.append((k,i,p,e,v))
 for i,t in enumerate(finaltags,1):
    q=quick(t);assert len(q)==3
    check('decision',i,1,asrate(q[0]['ceval'],3),asrate(q[0]['gsm'],3),*[asrate(r['gain'])for r in q],str(sum(r['judgement']=='同时满足'for r in q))+' / 3')
    for a in q:
        job=tuple(map(int,[a['B'],a['input'],a['output']]))
        old,new=[st.median(rates(tag,job))for tag in [a['ref'],a['tag']]]
        assert math.isclose(new/old-1,float(a['gain']))
 for i,t in enumerate(['q810','q410','mix10','rot10','joint10'],2):
    check('initial',i,1,*[asrate(r['gain'])for r in quick(t)],tagscore(t)['after'])
 for i,t in enumerate(['q810','adapt','adapt2','rep8'],1):check('adaptcompare',i,1,*[asrate(r['gain'])for r in quick(t)])
 for i,t in enumerate(['adapt2','adkv13','f7','both9'],1):check('components',i,1,*[asrate(r['gain'])for r in quick(t)])
 for i,tag in enumerate(['q410','g32','aware','fit4','fit2','mix10'],1):
    v=tagscore(tag)
    check('wce',i,1,*[v[k]for k in ['before','after','corrected','broken']],asrate(v['loss'],3))
 for i,tag in enumerate(['a8','w4','mix','rot','fit4','both9','n7'],1):
    v=tagscore(tag,'gsm')
    check('gsmres',i,1,*[v[k]for k in ['before','after','corrected','broken','invalid','truncated']])
 for i,v in enumerate(csvs('single'),1):check('serial',i,2,*[v[k]for k in ['batch_correct','after','corrected','broken']],asrate(v['loss'],3))
 for i,v in enumerate(agg('ref10b'),1):
    check('checkspeed',i,0,v['B'],v['input'],v['output'],f"{float(v['baseline']):.3f}",f"{float(v['tps']):.3f}",asrate(v['gain'],3))
 for i,t in enumerate(['ref10','q810','q410','rot10','joint10'],1):
    v=obj(t+'/startup')
    check('capacity',i,1,f"{v['kv_gib']:.2f}",v['block'],v['tokens'],f"{v['tokens']/315904:.2f}×")
 for i,t in enumerate(['xl2','xlboth','xltune','xlt3','gxl15','gxl9'],1):
    v=agg(t)
    check('longseq',i,1,*[asrate(r['gain']) for r in v],f"{float(v[-1]['baseline']):.3f}",f"{float(v[-1]['tps']):.3f}")
 for i,t in enumerate(['n11','n7','n10']):
    for j,v in enumerate(agg(t),1):
        tt=filtered(csvs('throughput'),dict(tag=t,input=v['input']))
        check('longperf',i*3+j,1,v['input'],f"{float(v['baseline']):.3f}",f"{float(v['tps']):.3f}",asrate(v['gain']),f"{float(tt['ttft'])/1000:.3f}")
 for i,r in enumerate([a for a in raw('vendor')if a['m']==32768],1):
    a,b=[st.median(r[k+'_samples'])/1000 for k in ('fused','native')]
    check('library',i,1,f'{a:.2f}',f'{b:.2f}',asrate(1-b/a),f"{4*r['m']*r['n']/2**30:.3f}")
 for i,n in enumerate([1,4,8]):
    for j,t in enumerate(['ref9','both9'],1):
        rr=filtered(csvs('throughput'),dict(tag=t,B=str(n),input='128',output='128'))
        check('service',2*i+j,2,*[f"{float(rr[a])/u:.{no}f}"for a,u,no in [('ttft',1,1),('tpot',1,2),('e2e',1000,3),('tps',1,2)]])
 rows=csvs('kv_fixed')
 for i,(x,y) in enumerate(zip(rows[:6],rows[6:]),1):
    check('fixedkv',i,0,x['B'],x['input'],x['output'],f"{float(x['tps0']):.2f}",f"{float(x['tps1']):.2f}",asrate(x['gain']),asrate(y['gain']))
 for i,key in enumerate(['mlp.gate_up_proj','mlp.down_proj','linear_attn.in_proj_qkvz','linear_attn.out_proj','self_attn.qkv_proj','self_attn.o_proj',None],1):
    x=[a for a in raw('refit4') if key is None or a['name']==key]
    check('refit',i,1,len(x),*[asrate(st.mean(r[k]for r in x))for k in ['raw','before','after']])
 for i,v in enumerate([64,128,256,512],1):pass
 for i,n in enumerate([128,512,2048,4096],1):
    obs=[r for r in raw('fastverify')if r.get('n')==n and 'paired' in r]
    a,b=(st.median(st.median(x[k+'_samples'])for x in obs)for k in ['stock','paired'])
    check('pairedtime',i,0,n,f'{a:.2f}',f'{b:.2f}',asrate(1-b/a,1),len(obs))
 for i,n in enumerate([1,128,512,2048,3072,3073,4096],1):
    z=filtered(raw('paged'),dict(n=n,p=3072))
    check('pageerr',i,0,n,*[asrate(z[k],3) for k in ['to_fp','fused_ref','sep_fused','k_rel','v_rel']])
 for i,(n,k)in enumerate([(32,8),(112,8),(224,8),(384,4),(768,4),(1536,4)],1):
    for j,t in enumerate(['longbf','longrot','both9'] if k==8 else ['xl0','xlr','n7'],3):
        xs=[v for v in raw(t+'/retrieval')if v['lines']==n]
        check('ret',i,j,str(sum(r['hit']for r in xs))+' / '+str(len(xs)))
        check('ret',i,1,f"{min(x['n']for x in xs)} 至 {max(x['n']for x in xs)}",k)
 for i,(n,d) in enumerate(zip(['computer_architecture','basic_medicine','advanced_mathematics','accountant','high_school_geography','art_studies'],[5,1,3,22,7,24]),1):
    r=[filtered(raw(q+'/ceval'),dict(subject=n,id=d))for q in ['ref9','both9']]
    check('cexample',i,1,d,r[0]['gold'],r[0]['pred'],r[1]['pred']or'未得到有效选项')
 # Compare a second implementation for correct BF16 rounding on the CPU.
 import numpy as np
 u=np.arange(1,524289,dtype='float32')
 sx=np.float32(1/127);sw=np.float32(np.float16(sx))
 def bf(z):
    bits=z.view('uint32')
    return ((bits+0x7fff+((bits>>16)&1))&0xffff0000).view('float32')
 x=(u*sx)*sw;y=u*(sx*sw)
 ns=np.where(bf(x)!=bf(y))[0];assert len(ns)==3
 for j,p in enumerate(ns,1):
    check('roundcase',j,0,int(u[p]),f'{x[p]:.9f}',f'{y[p]:.9f}',float(bf(x)[p]),float(bf(y)[p]))
 print('Raw numeric checks',sum(counts.values()),'cells from',len(counts),'tables. Errors',len(bad),bad[:20])
 assert not bad
