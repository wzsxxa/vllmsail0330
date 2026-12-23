from inspectdoc import *
import json
from eq import build as formula_render
def standard(s):
    return s.replace('％','%')
chapter=os.environ.get('CHAPTER',Path.cwd().name)
dataset=json.loads(Path('ledger.json').read_text()) if Path('ledger.json').exists() else {'tables':{},'fields':{}}
links=json.loads(Path('links.json').read_text())if Path('links.json').exists()else{}
title={
'11':'第十一章 大模型加载与单卡图优化方案',
'13':'第十三章 多卡并行与分布式推理加速方案',
'20':'第二十章 长上下文服务与多模态 Agent 端到端加速方案'}[chapter]
def field(s):
    return re.sub(r'\{\{([A-Za-z0-9_.]+)\}\}',lambda k:str(dataset['fields'][k[1]]),s)

from copy import deepcopy as cp
from docx.shared import Pt,Length
from docx.oxml import OxmlElement as ox
from docx.enum.text import WD_PARAGRAPH_ALIGNMENT as Align
import sys,io,json,hashlib,os,unicodedata,math
from itertools import chain
from PIL import Image
from docx.opc.constants import RELATIONSHIP_TYPE as R
import datetime
work=Path.cwd()
out=Path(os.environ.get('OUT','run'))
out.mkdir(exist_ok=True)
config=json.loads(Path('special.json').read_text())if Path('special.json').exists()else {}
def element(k,**data):
    t=ox(k)
    for a,b in data.items():t.set(qn('w:'+a),str(b))
    return t
def clear_thousands(s):
    return re.sub(r'(?<=\d),(?=\d{3}(?!\d))','',s)
def clean(s):
    return standard(clear_thousands(s.strip()).replace('¹',''))
def save(name,thing):
    (out/name).write_text(json.dumps(thing,ensure_ascii=False,indent=1))
items=[];ref={};namekeys=[]
a=b=tn=fn=0
sec=''
for src in sorted(Path('.').glob('[0-9][0-9].txt')):
 if int(src.stem)>int(os.environ.get("THROUGH",99)):continue
 for ln,line in enumerate(src.read_text().splitlines()):
    if not line.strip():continue
    line=field(line.strip())
    if line.startswith('!'):
        ident=line[1:];tab=dataset['tables'][ident]
        line='@'+ident+'|'+' '.join(map(str,tab['widths']))+'|'+tab['title']
    if line.startswith('|'):
        value=[x.strip() for x in line[1:].split('|')]
        assert items[-1]['kind']=='T'and len(value)==len(items[-1]['widths']),line
        items[-1]['rows'].append(value)
        continue
    line=standard(line)
    key=src.stem+'_'+str(ln+1)
    item=dict(kind='p',label='',text=line,src=key)
    if line.startswith('#'):
        hh,key,st=line.split(' ',2)
        if hh=='#':
            a+=1;b=0;sec=chapter+'.'+str(a)
        else:b+=1
        item.update(kind='h'+str(len(hh)+1),label=sec+('.'+str(b)if b else ''),text=st)
    elif line[0]=='@':
        key,spec,st=line[1:].split('|',2);tn+=1;old=0
        widths=list(map(float,spec.split()));table=[]
        if key in dataset['tables']:table=dataset['tables'][key]['rows']
        item.update(kind='T',label='表 '+chapter+'-'+str(tn),text=st,widths=widths,rows=table,old=old)
    elif line[0]=='+':
        key,st=line[1:].split('|',1);fn+=1
        item.update(kind='F',label='图 '+chapter+'-'+str(fn),text=st)
    elif line[0]=='=':
        idx=line[1:];key='eq'+str(ln+1)+'_'+src.stem
        item.update(kind='E',n=idx,text=idx)
    assert key not in namekeys,key
    namekeys.append(key)
    item.update(key=key,id=len(items)+1)
    if item['label']:ref[key]=(item['label'],len(items)+1)
    items.append(item)
for item in items:
    key=item['key']
    if item['kind']=='T':
        assert item['rows']and all(len(r)==len(item['widths'])for r in item['rows']),key
        if not item['old']:continue
        repls=config.get('custom',{}).get(key,{})
        for addr,st in repls.items():
            if addr.isdigit():item['rows'][int(addr)]=st.split('|')
            else:
                rr,cc=map(int,addr.split('.'));item['rows'][rr][cc]=st
        assert all(len(r)==len(item['widths'])for r in item['rows']),key
def face(no=1):
    return cp(ps[no]._p.xpath('./w:r/w:rPr')[0])
def emitxml(p,s,pr,anchor=''):
    r=ox('w:r')
    if pr is not None:r.append(pr)
    t=ox('w:t');t.set('{http://www.w3.org/XML/1998/namespace}space','preserve');t.text=s
    r.append(t)
    if anchor:
        link=element('w:hyperlink',anchor=anchor,history='1')
        p.append(link);link.append(r)
    else:p.append(r)
def anchor(n):return 'tech'+chapter+'_%03d'%n
def content(p,st,tmp=1):
    for s in re.split(r'(\[\[\w+\]\]|\*\*[^*]+\*\*|\[\w+\|[^\]]+\])',st):
        if not s:continue
        attrs=face(tmp)
        if s.startswith('[['):
            dest=s[2:-2];v,num=ref[dest]
            emitxml(p,v,attrs,anchor(num))
        elif s.startswith('['):
            key,captiontxt=s[1:-1].split('|',1)
            refid=d.part.relate_to(links[key],R.HYPERLINK,is_external=True)
            link=ox('w:hyperlink');link.set(qn('r:id'),refid)
            attrs.append(element('w:color',val='155779'))
            emitxml(link,captiontxt,attrs)
            p.append(link)
        elif s.startswith('**'):
            attrs.find(qn('w:b')).set(qn('w:val'),'1')
            emitxml(p,s[2:-2],attrs)
        else:emitxml(p,s,attrs)
def bm(p,n):
    p.insert(1,element('w:bookmarkStart',id=n,name=anchor(n)));p.append(element('w:bookmarkEnd',id=n))
def newpara(tpl=1):
    p=ox('w:p');p.append(cp(ps[tpl]._p.pPr))
    return p
def append(p):
    body.insert(len(body)-1,p)
    return Paragraph(p,d)
def styp(p):
    return Paragraph(p,d).paragraph_format
def caption(it):
    p=newpara(4);content(p,it['label']+'    '+it['text'],4);bm(p,it['id'])
    if it['kind']=='F':
        styp(p).keep_with_next=False;styp(p).space_before=Pt(2)
        styp(p).space_after=Pt(7)
    else:styp(p).space_before=Pt(4)
    append(p)
    return p
def hstyle(n):return {1:0,2:11,3:12}[n]
def head(s,n,id=None):
    tpl=hstyle(n)
    p=newpara(tpl);content(p,s,tpl)
    if id:bm(p,id)
    f=styp(p);f.page_break_before=False
    if n==2:f.space_before=Pt(10 if id!=1 else 3);f.space_after=Pt(5)
    if n==3:f.space_before=Pt(6);f.space_after=Pt(5.5)
    append(p)
    return p
def mkpic(it):
    f=Path('graphs/figs')/(it['key']+'.png')
    pnew=ox('w:p');pnew.append(cp(fig[0]._p.pPr))
    pw=append(pnew)
    picture=pw.add_run().add_picture(str(f),width=Pt(config.get('fwidth',{}).get(it['key'],450)))
    picture._inline.docPr.set('descr',it['label']+' '+it['text']);picture._inline.docPr.set('title',it['text'])
    caption(it)
    return pnew
def equation(it):
    p=formula_render(eq[0]._p,it['n'])
    append(p)
    return p
def maketab(it):
    c=caption(it)
    table=cp(table_style._tbl);widths=config.get('width',{}).get(it['key'],it['widths'])
    w=[int(round(9066*x/sum(widths)))for x in widths]
    w[-1]+=9066-sum(w)
    g=table.find(qn('w:tblGrid'));g.clear()
    for v in w:g.append(element('w:gridCol',w=v))
    examples=table.xpath('w:tr')[:2]
    for r in table.xpath('w:tr'):table.remove(r)
    rows=it['rows']
    assert len(w)==len(rows[0]),it['key']
    sz=config.get('tsize',{}).get(it['key'],21)
    side=50 if len(w)>=6 else 72
    ht=config.get('line',{}).get(it['key'],config.get('cell_line',332 if len(rows)<10 else 320))
    top=config.get('padding',{}).get(it['key'],config.get('cell_padding',53 if len(rows)<=8 else 43))
    for j,row in enumerate(rows):
        ex=examples[0 if j==0 else 1];r=cp(ex)
        for a in r.xpath('w:tc'):r.remove(a)
        for i,(v,st)in enumerate(zip(w,row)):
            cell=cp(ex.xpath('w:tc')[0])
            cell.xpath('w:tcPr/w:tcW')[0].set(qn('w:w'),str(v))
            for margin in list(cell.xpath('w:tcPr/w:tcMar')[0]):
                margin.set(qn('w:w'),str(top if E.QName(margin).localname in ('top','bottom')else side))
            p=cell.xpath('w:p')[0]
            p.pPr.find(qn('w:spacing')).set(qn('w:line'),str(ht))
            run=p.xpath('w:r')[0];run.xpath('w:t')[0].text=st
            for z in run.xpath('w:rPr/w:sz|w:rPr/w:szCs'):z.set(qn('w:val'),str(sz))
            if re.search('⁻[⁰¹²³⁴⁵⁶⁷⁸⁹]',st):
                pre,post=st.split('⁻')
                run.xpath('w:t')[0].text=pre
                power=cp(run)
                power.xpath('w:t')[0].text='−'+unicodedata.normalize('NFKC',post)
                power.xpath('w:rPr')[0].append(element('w:vertAlign',val='superscript'))
                p.append(power)
            pr=styp(p);pr.keep_with_next=(j!=len(rows)-1 and it['key']not in config.get('split',[])) or j==0
            if len(w)>2 and i>0 and max(len(rr[i])for rr in rows)<=22:
                pr.alignment=Align.CENTER
            if i==0 and all(len(rr[i])<=7 for rr in rows):pr.alignment=Align.CENTER
            r.append(cell)
        table.append(r)
    append(table)
    return c
body=d._element.body
for c in list(body):
 if c.tag!=qn('w:sectPr'):body.remove(c)
for k,rel in list(d.part.rels.items()):
    if rel.reltype in (R.IMAGE,R.HYPERLINK):d.part.drop_rel(k)
head(title,1)
last=None
for i,it in enumerate(items):
    k=it['kind'];txt=it['text'];key=it['key']
    kp=False
    if k.startswith('h'):
        p=head(it['label']+('    ' if k=='h2' else '  ')+txt,int(k[1]),it['id'])
    elif k=='T':p=maketab(it)
    elif k=='F':p=mkpic(it)
    elif k=='E':p=equation(it)
    else:
        p=newpara();content(p,txt)
        fmt=styp(p)
        fmt.keep_together=False;fmt.widow_control=True;fmt.keep_with_next=False;fmt.line_spacing=Pt(config.get('bodyline',23))
        fmt.space_after=Pt(config.get('bodyafter',3.8))
        if last=='T':fmt.space_before=Pt(6.1)
        if (i+1<len(items) and items[i+1]['kind']=='E') or key in config.get('keep',[]):
            fmt.keep_with_next=True
        append(p)
    if key in config.get('break',[]):styp(p).page_break_before=True
    if key in config.get('mobile',[]):styp(p).keep_together=True
    if key in config.get('trim',{}):
        for r in p.xpath('.//w:rPr'):r.append(element('w:spacing',val=config['trim'][key]))
    if key in config.get('air',{}):styp(p).space_before=Pt(config['air'][key])
    last=k
    it['printed']=fulltxt(p)
for it in items:
    if it['kind']in ['T','F']and not any('[['+it['key']+']]'in e['text']for e in items):
        print('No reference',it['key'])
docprops=d.core_properties
docprops.title=title
docprops.subject='大模型推理计算图优化与多卡调度研发服务'
docprops.author='';docprops.last_modified_by='';docprops.comments='';docprops.keywords=title
docprops.modified=datetime.datetime.now(datetime.timezone.utc)
d.save(out/'chapter.docx')
save('layout.json',items)
print('sections',a,'subsections',sum(it['kind']=='h3'for it in items),'figures',fn,'tables',tn,'objects',len(items),'body chars',sum(len(i['printed'])for i in items if i['kind']=='p'),'math',len(d._element.xpath('.//m:oMath')))
doc=out/'chapter.docx'
with zipfile.ZipFile(doc)as z:
    zz={k:z.read(k)for k in z.namelist() if k!='word/_rels/fontTable.xml.rels'and not k.startswith('word/fonts/')}
def asxml(n):return E.tostring(n,encoding='UTF-8',xml_declaration=True,standalone=True)
table=E.fromstring(zz['word/fontTable.xml'])
for node in list(table):
    for k in list(node):
        if E.QName(k.tag).localname.startswith('embed'):node.remove(k)
for name,alt in [('Arial Unicode MS','Noto Sans CJK SC'),('Times New Roman','Liberation Serif'),('Songti SC','Noto Serif CJK SC')]:
    node=next((x for x in table if x.get(qn('w:name'))==name),None)
    if node is None:
        node=element('w:font',name=name);table.append(node)
    existing=node.find(qn('w:altName'))
    if existing is not None:node.remove(existing)
    node.insert(0,element('w:altName',val=alt))
zz['word/fontTable.xml']=asxml(table)
settings=E.fromstring(zz['word/settings.xml'])
for it in list(settings):
    if E.QName(it).localname in ('embedTrueTypeFonts','saveSubsetFonts'):settings.remove(it)
zz['word/settings.xml']=asxml(settings)
with zipfile.ZipFile(doc,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for k,v in zz.items():z.writestr(k,v)
