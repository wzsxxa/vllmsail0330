from pathlib import Path
from docx import Document
from docx.shared import Pt,Mm,RGBColor
from docx.oxml import OxmlElement as X
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH as A,WD_TAB_ALIGNMENT as TA,WD_LINE_SPACING
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT as CV,WD_ROW_HEIGHT_RULE as RH,WD_TABLE_ALIGNMENT as AT
import math,json,re,os,sys,collections,statistics as st
from PIL import Image
R=Path('../实验/results')
Z=Path(os.getenv('Z','export'))
F=Z/'figs';F.mkdir(parents=True,exist_ok=True)
NAVY='14334C';TEAL='066D72';INK='192F3F';LIGHT='EAF3F3';GREY='486172';RED='98451D'
SANS='Noto Sans CJK SC';SERIF='Noto Serif CJK SC'
def col(c):return RGBColor.from_string(c)
def el(key,**kw):
    t=X('w:'+key)
    for k,v in kw.items():t.set(qn('w:'+k),str(v))
    return t
def fmt(run,pt=11.5,c=INK,b=False,ff=SERIF,latin='Liberation Serif'):
    r=run;r.bold=b;r.font.name=latin;r.font.size=Pt(pt);r.font.color.rgb=col(c)
    pr=r._element.get_or_add_rPr();f=pr.rFonts
    f.set(qn('w:eastAsia'),ff)
    pr.append(el('lang',val='en-US',eastAsia='zh-CN'))
    return r
def text(p,t,pt=11.5,c=INK,b=False,ff=SERIF,latin='Liberation Serif'):
    for i,line in enumerate(str(t).split('**')):
        if 'ᵢ' in line or 'ⱼ'in line or 'ᵀ' in line:
            spans=[(line,'DejaVu Sans')]
        else:
            tok=re.split(r'(10⁻[⁰¹²³⁴⁵⁶⁷⁸⁹]+|⌊[^⌋]*⌋)',line)
            spans=[(s,('DejaVu Sans'if j%2 else latin))for j,s in enumerate(tok)if s]
        for s,chosen in spans:
            fmt(p.add_run(s),pt,TEAL if i%2 else c,True if i%2 else b,SANS if i%2 else ff,chosen)
def para(p,h=21,before=0,after=0,align=A.JUSTIFY,ind=0):
    a=p.paragraph_format;a.alignment=align
    a.space_after=Pt(after);a.space_before=Pt(before);a.line_spacing=Pt(h)
    a.first_line_indent=Pt(ind);a.widow_control=False;a.keep_together=False;a.keep_with_next=False
    pr=p._element.get_or_add_pPr()
    for k in ['autoSpaceDE','autoSpaceDN','snapToGrid']:pr.append(el(k,val="0"))
    return p
def rule(p,side='bottom',c='C6D5DD',sz=6,space=4):
    pr=p._p.get_or_add_pPr()
    b=el('pBdr');b.append(el(side,val='single',sz=sz,color=c,space=space));pr.append(b)
def link(p,label,url,pt=9.5):
    from docx.opc.constants import RELATIONSHIP_TYPE as RT
    rid=p.part.relate_to(url,RT.HYPERLINK,is_external=True)
    n=el("hyperlink");n.set(qn('r:id'),rid)
    r=fmt(p.add_run(label),pt,TEAL,True,SANS,'Liberation Sans')
    n.append(r._r);p._p.append(n)
def ilink(p,label,page,pt,underline=True):
    n=el('hyperlink',anchor='part_'+str(page))
    r=fmt(p.add_run(str(label)),pt,TEAL,True,SANS,'Liberation Sans')
    r.underline=underline;n.append(r._r);p._p.append(n)
def bookmark(p,num):
    k=el('bookmarkStart',id=str(num),name='part_'+str(num))
    p._p.insert(1,k);p._p.append(el('bookmarkEnd',id=str(num)))
def tab(p,width=468):
    p.paragraph_format.tab_stops.add_tab_stop(Pt(width),TA.RIGHT)
def pagefield(p):
    r=fmt(p.add_run(),9.5,NAVY,True,SANS,'Liberation Sans')
    r._r.append(el('fldChar',fldCharType='begin'))
    ins=el('instrText');ins.text=' PAGE ';r._r.append(ins);r._r.append(el('fldChar',fldCharType='end'))
def paragraphdoc():
    d=Document()
    s=d.sections[0];s.page_width=Mm(210);s.page_height=Mm(297)
    s.left_margin=s.right_margin=Pt(63);s.top_margin=Pt(64);s.bottom_margin=Pt(59)
    s.header_distance=Pt(28);s.footer_distance=Pt(26)
    d.styles['Normal'].font.name='Liberation Serif'
    d.styles['Normal'].font.size=Pt(11.5)
    for i in [1,2,3]:
        h=d.styles[f'Heading {i}'];h.font.name='Liberation Sans';h.font.color.rgb=col(NAVY)
    pr=s._sectPr
    for g in pr.findall(qn('w:docGrid')):pr.remove(g)
    s.header.paragraphs[0].style='Normal';s.footer.paragraphs[0].style='Normal'
    h=para(s.header.paragraphs[0],16,align=A.LEFT);tab(h);rule(h)
    text(h,'中移九天    /    大模型推理计算图优化与多卡调度研发服务',8.6,NAVY,False,SANS,'Liberation Sans')
    text(h,'\t总体技术方案    ·    真武 810E',8.6,TEAL,True,SANS,'Liberation Sans')
    f=para(s.footer.paragraphs[0],15,align=A.LEFT);tab(f);rule(f,'top')
    text(f,'第十六章    INT8 / INT4 量化适配与推理优化',8.5,GREY,False,SANS,'Liberation Sans')
    text(f,'\t',9);pagefield(f);text(f,'    /    72',8.5,GREY,False,SANS,'Liberation Sans')
    import datetime
    now=datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0,tzinfo=None)
    d.core_properties.created=now
    d.core_properties.modified=now
    d.core_properties.language='zh-CN'
    d.core_properties.keywords='量化、精度评估、端到端推理、分页缓存'
    d.core_properties.title="第十六章  INT8/INT4 量化适配与推理优化方案"
    d.core_properties.author='技术方案编制'
    d.core_properties.comments='量化专题及实验验证。独立页码。'
    d.core_properties.subject="总体技术方案（真武810E版）"
    return d
def rows(path):
    with open(R/path,encoding='utf-8') as f:return [json.loads(t) for t in f if t.startswith('{')]
def avg(a):return st.mean(a)
def pct(x,n=2):return f'{x*100:.{n}f}%'
def med(a):return st.median(a)
def group(rows,ks):
    out=collections.defaultdict(list)
    for a in rows:out[tuple(a[k] for k in ks)].append(a)
    return out
def mean(a,k):return avg(x[k] for x in a)
def load(p):return json.loads((R/p).read_text())
def values(a,k):return [x[k] for x in a]
parts=['','量化目标与技术现状','模型特征与误差定位','总体架构与系统集成','权重转换与模型适配','低比特计算与反量化融合','KV 分布与随机 Hadamard 旋转','K 端码本与 V 端均匀量化','分页读写与注意力融合','精度修正与分层保护','精度与服务性能联合验证','技术结论与适用范围']
starts=[0,1,7,14,18,26,35,42,49,57,63,71]
pages={}
def P(num,title,src):
    global current
    assert num not in pages
    current=pages[num]=dict(title=title,src=src,els=[])
def put(t,*args):current['els'].append((t,args))
def p(*ss):
    for s in ss:put('p',s)
def sub(s):put('sub',s)
def tabular(title,header,data,w,left=(),pt=9.6):
    assert len(header)==len(w) and all(len(row)==len(w) for row in data),title
    put('table',title,[header]+list(data),[v*468/sum(w) for v in w],left,pt)
def fig(name,title,height=182):put('fig',name,title,height)
def call(s):put('call',s)
def eq(s):put('eq',s)
def note(s):put('note',s)
def code(*s):put('code',s)
def ref(tag,title,url,desc):put('ref',tag,title,url,desc)
def render(selected,filename,fits):
    d=paragraphdoc()
    nf=nt=0
    index={}
    for page,data in sorted(pages.items()):
        part=max(i for i,v in enumerate(starts) if page>=v)
        short=('16' if page==1 else f'16.{part}.{page-starts[part]+(part!=1)}')
        if page not in selected:
            nf+=sum(t=='fig' for t,a in data['els']);nt+=sum(t=='table' for t,a in data['els']);continue
        adj=fits.get(str(page),{})
        bsize=adj.get('body',12.0); lh=adj.get('lh',25.4); delta=adj.get('more',2)
        fac=adj.get('scale',1.105)
        h=para(d.add_paragraph(style='Heading 2' if page==2 or page in starts[2:] else 'Normal'),17,after=5,align=A.LEFT);tab(h)
        if index:h.paragraph_format.page_break_before=True
        index[page]=dict(title=data['title'],number=short,src=data['src'])
        text(h,f'16.{part}    {parts[part]}' if page>1 else '第十六章     /     量化技术专题',9.8,TEAL,True,SANS,'Liberation Sans')
        text(h,'\t',9.8)
        if page==2:text(h,short,9.8,TEAL,True,SANS,'Liberation Sans')
        else:ilink(h,short if page>1 else '规范与证据索引    02',2,9.8,False)
        t=d.add_paragraph(style='Heading 1' if page==1 else 'Heading 3')
        para(t,33 if page==1 else 30,after=10+delta,align=A.LEFT)
        title=data['title']
        text(t,title,20.2 if page==1 else (17.6 if len(title)<26 else 16.4),NAVY,True,SANS,'Liberation Sans')
        bookmark(t,page)
        for typ,a in data['els']:
            if typ=='p':
                para0=para(d.add_paragraph(),lh,after=max(2,5+delta),ind=2*bsize)
                text(para0,a[0],bsize)
            elif typ=='sub':
                para0=para(d.add_paragraph(),21+delta,before=4,after=3,align=A.LEFT)
                text(para0,a[0],12.3,NAVY,True,SANS,'Liberation Sans')
            elif typ=='eq':
                e=para(d.add_paragraph(),24,before=2,after=7,align=A.CENTER)
                text(e,a[0],11.7,NAVY,True,SANS,'Liberation Serif')
            elif typ=='note':
                e=para(d.add_paragraph(),15,before=2,after=5,align=A.LEFT)
                text(e,a[0],9.1,GREY,False,SANS,'Liberation Sans')
            elif typ=='ref':
                tag,title,url,desc=a
                e=para(d.add_paragraph(),18,before=4,after=0,align=A.LEFT)
                text(e,tag+'   ',10,NAVY,True,SANS,'Liberation Sans');link(e,title,url,10)
                e=para(d.add_paragraph(),16,before=0,after=4,align=A.LEFT)
                text(e,desc,9.1,GREY,False,SANS,'Liberation Sans')
            elif typ=='call':
                c=para(d.add_paragraph(),19+delta,before=7,after=6,align=A.JUSTIFY)
                c.paragraph_format.left_indent=Pt(11);c.paragraph_format.right_indent=Pt(7)
                rule(c,'left',TEAL,19,8)
                text(c,a[0],10.5,NAVY,False,SANS,'Liberation Sans')
            elif typ=='code':
                for j,line in enumerate(a[0]):
                    c=para(d.add_paragraph(),16.2,before=5 if not j else 0,after=7 if j==len(a[0])-1 else 0,align=A.LEFT)
                    c._p.get_or_add_pPr().append(el('shd',fill='EDF3F6'));c.paragraph_format.left_indent=Pt(9)
                    text(c,line,9.0,NAVY,False,SANS,'DejaVu Sans Mono')
            elif typ=='jumps':
                c=para(d.add_paragraph(),20,after=3,align=A.LEFT)
                for j,(num,label)in enumerate(a[0]):
                    if j:text(c,'      /      ',9.5,GREY,False,SANS,'Liberation Sans')
                    ilink(c,label+' '+str(num),num,9.5)
            elif typ=='table':
                nt+=1
                label,grid,widths,left,pt=a;pt+=.4
                c=para(d.add_paragraph(),18,before=4,after=4,align=A.LEFT)
                text(c,f'表 16-{nt}    ',9.8,TEAL,True,SANS,'Liberation Sans')
                text(c,label,9.8,NAVY,True,SANS,'Liberation Sans')
                tab1=d.add_table(rows=0,cols=len(widths));tab1.alignment=AT.CENTER;tab1.autofit=False
                pr=tab1._tbl.tblPr
                mar=el('tblCellMar')
                for xx,value in [('left',95),('right',95),('top',48),('bottom',48)]:mar.append(el(xx,w=value,type='dxa'))
                pr.append(mar)
                for i,w in enumerate(widths):tab1.columns[i].width=Pt(w)
                for j,row in enumerate(grid):
                    r=tab1.add_row();r.height_rule=RH.AT_LEAST;r.height=Pt((25.5 if j else 26.0)*fac)
                    rp=r._tr.get_or_add_trPr();rp.append(el('cantSplit'))
                    if j==0:rp.append(el('tblHeader'))
                    for k,cell in enumerate(r.cells):
                        cell.width=Pt(widths[k]);cell.vertical_alignment=CV.CENTER
                        pp=cell._tc.get_or_add_tcPr()
                        pp.append(el('shd',fill=NAVY if not j else ('EAF2F4' if j%2 else 'F6F9FA')))
                        align=A.LEFT if k==0 or k in left else A.RIGHT
                        q=para(cell.paragraphs[0],(pt+5.3)*max(.94,fac),align=align)
                        if page==2 and j>0 and k==2:
                            target=int(str(row[k]).split('—')[0])
                            ilink(q,row[k],target,pt)
                        else:text(q,str(row[k]),pt,'FFFFFF' if j==0 else INK,not j,SANS,'Liberation Sans')
                para(d.add_paragraph(),6,align=A.LEFT)
            elif typ=='fig':
                nf+=1
                name,caption,h0=a
                src=F/(name+'.png')
                w,h=Image.open(src).size
                w0=min(467,(adj.get('figure',h0)+delta)*w/h)
                c=d.add_paragraph();c.alignment=A.CENTER;c.paragraph_format.space_before=Pt(2);c.paragraph_format.space_after=Pt(0);c.paragraph_format.line_spacing=1.
                rr=c.add_run();pic=rr.add_picture(str(src),width=Pt(w0))
                pic._inline.docPr.set('descr',f'图16-{nf} '+caption)
                pic._inline.docPr.set('title',caption)
                c=para(d.add_paragraph(),16,before=0,after=6,align=A.CENTER)
                text(c,f'图 16-{nf}    ',9.2,TEAL,True,SANS,'Liberation Sans')
                text(c,caption,9.2,GREY,False,SANS,'Liberation Sans')
        n=para(d.add_paragraph(),14,before=7,align=A.LEFT)
        rule(n,'top','C6D5DD',4,3)
        text(n,'依据   '+data['src'],9.0,GREY,False,SANS,'Liberation Sans')
    print('tables',nt,'figures',nf,'pages',len(index))
    (Z/(filename+'.json')).write_text(json.dumps(index,ensure_ascii=False,indent=1))
    d.save(Z/(filename+'.docx'))
