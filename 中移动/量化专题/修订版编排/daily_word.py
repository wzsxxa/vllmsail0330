from daily_report import *
import docx
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH as Align, WD_TAB_ALIGNMENT as Tab
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT,WD_ROW_HEIGHT_RULE
from docx.shared import Pt,Mm,RGBColor
from datetime import datetime
mdwrite()
if os.environ.get('ONEPAGE'):
    pages=pages[:1]
    out=Path('today/one');out.mkdir(exist_ok=True)
navy='142F49';teal='006D70';body='263F53';soft='456072';slate='587083';line='BFD3DB';rust='8E482E';white='FFFFFF';dark='133650'
doc=docx.Document()
sect=doc.sections[0]
sect.page_width=Mm(210);sect.page_height=Mm(297)
sect.left_margin=sect.right_margin=Mm(18.8)
sect.top_margin=Mm(19.5);sect.bottom_margin=Mm(18)
sect.header_distance=Mm(9.3);sect.footer_distance=Mm(8)
W=(sect.page_width-sect.left_margin-sect.right_margin)/12700
def node(what,**attrs):
    e=OxmlElement('w:'+what)
    for a,v in attrs.items():e.set(qn('w:'+a),str(v))
    return e
def setrun(r,size=11,color=body,b=False,cn='Noto Sans CJK SC',en='Liberation Sans'):
    r.font.size=Pt(size)
    r.font.name=en
    r.font.bold=b
    r.font.color.rgb=RGBColor.from_string(color)
    prop=r._element.get_or_add_rPr()
    prop.rFonts.set(qn('w:eastAsia'),cn)
    prop.rFonts.set(qn('w:cs'),en)
    prop.append(node('lang',val='en-US',eastAsia='zh-CN'))
    return r
def combine(p,s,size,color,b=False):
    return setrun(p.add_run(s),size,color,b)
def formats(p,lh=17,pre=0,post=0,align=Align.LEFT):
    f=p.paragraph_format
    f.alignment=align
    f.line_spacing=Pt(lh);f.space_before=Pt(pre);f.space_after=Pt(post);f.widow_control=False
    pp=p._p.get_or_add_pPr()
    for k in ('snapToGrid','autoSpaceDE','autoSpaceDN'):pp.append(node(k,val=0))
    return p
def border(p,side):
    z=node('pBdr')
    z.append(node(side,val='single',sz=6,space=4,color=line))
    p._p.get_or_add_pPr().append(z)
def field(p,s):
    x=node('fldSimple',instr=s)
    r=setrun(p.add_run('1'),9.3,navy,True)
    x.append(r._r);p._p.append(x)
pn=doc.styles['Normal']
pn.font.name='Liberation Sans';pn.font.size=Pt(11.5)
pn._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'Noto Sans CJK SC')
for name in ('Heading 1','Heading 2','Normal'):
    pp=doc.styles[name]._element.get_or_add_pPr()
    pp.append(node('snapToGrid',val=0))
    rp=doc.styles[name]._element.get_or_add_rPr()
    for k in ('asciiTheme','eastAsiaTheme','hAnsiTheme','cstheme'):
        if rp.rFonts is not None:rp.rFonts.attrib.pop(qn('w:'+k),None)
header=formats(sect.header.paragraphs[0],14)
header.style=doc.styles["Normal"]
header.paragraph_format.tab_stops.add_tab_stop(Pt(W-1),Tab.RIGHT)
combine(header,'真武 810E',9.4,teal,True)
combine(header,'     /     INT8、INT4 与 KV Cache 量化',9.1,soft)
combine(header,'\t实验汇报     2026.12.22',9.2,soft,True)
border(header,'bottom')
footer=formats(sect.footer.paragraphs[0],14)
footer.style=doc.styles["Normal"]
footer.paragraph_format.tab_stops.add_tab_stop(Pt(W-1),Tab.RIGHT)
combine(footer,'中移动   /   总体技术方案    ·    第十六章量化实验',9,slate)
combine(footer,'\t',9,slate)
if len(pages)>1:
    field(footer,'PAGE');combine(footer,'    /    '+str(len(pages)),9.4,slate)
else:combine(footer,'技术方案修订版    ·    实验摘要',9.4,slate)
border(footer,'top')
def table_word(t):
    rows=t['rows'];nw=len(t['widths']);w=[Pt(W*v/sum(t['widths']))for v in t['widths']]
    tbl=doc.add_table(rows=0,cols=nw)
    tbl.autofit=False;tbl.alignment=WD_TABLE_ALIGNMENT.CENTER
    tp=tbl._tbl.tblPr
    mg=node('tblCellMar')
    for side in ('left','right','top','bottom'):
        mg.append(node(side,w=0 if side in ['top','bottom']else 48,type='dxa'))
    tp.append(mg)
    for col,width in zip(tbl.columns,w):col.width=width
    for i,vs in enumerate(rows):
        row=tbl.add_row();row.height=Pt(t['lh']+1.5);row.height_rule=WD_ROW_HEIGHT_RULE.AT_LEAST
        pr=row._tr.get_or_add_trPr()
        pr.append(node('cantSplit'))
        if not i:pr.append(node('tblHeader',val=1))
        for j,(c,v) in enumerate(zip(row.cells,vs)):
            c.width=w[j];c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            hi=i in t['hl']
            shaded=dark if not i else 'DCF1EE' if hi else ('EEF4F7'if i%2 else 'F7FAFC')
            c._tc.get_or_add_tcPr().append(node('shd',val='clear',fill=shaded))
            color=white if not i else '006260' if hi else body
            if i and idx in [2,4,9,13,14] and v.startswith('−'):color=rust
            fsize=t['size'] if i else t['size']-.25
            p=formats(c.paragraphs[0],fsize+4.2,0,0,Align.LEFT if j in t['left']else Align.CENTER)
            if j in t['left']:p.paragraph_format.left_indent=Pt(4.5)
            r=combine(p,v,fsize,color,hi or not i)
def headline(k,title):
    p=formats(doc.add_paragraph(style='Heading 1'),30,0,6)
    p.paragraph_format.page_break_before=k>1
    combine(p,f'{k:02d}   ',17,teal,True)
    combine(p,title,20 if len(title)<23 else 18.7,navy,True)
def title2(x):
    p=formats(doc.add_paragraph(style='Heading 2'),18,pre,3)
    combine(p,x,12.2,teal,True)
def para(s,before=0,after=0,size=None,lh=None,c=body):
    p=formats(doc.add_paragraph(),lh or L,before,after,Align.JUSTIFY)
    combine(p,s,size or fs,c)
    return p
info={}
tuning={}
if Path('today/tune.json').exists():tuning=json.load(open('today/tune.json'))
for idx,page in enumerate(pages,1):
    L,fs,pre=tuning.get(str(idx),(21,12,10))
    headline(idx,page['title'])
    if 'body'in page:
        for j,(label,desc) in enumerate(zip(labels,page['body']),1):
            title2(f'{idx}.{j}   '+label)
            para(desc,after=6 if j==5 else 0)
    else:
        for desc in page['notes']:para(desc,after=6)
    table_word(page['tab'])
    para(page['end'],before=7)
    for extra in page.get('additional',[]):
        if extra.startswith('14.'):title2(extra)
        else:para(extra,after=3)
    pp=para(page['sources'],before=7,size=9.3,lh=15,c=slate)
    pp.alignment=Align.LEFT
doc.core_properties.title='真武 810E 量化推理实验汇报'
doc.core_properties.subject='INT8、INT4 与 4 位 KV Cache 的实验方案、同卡对照及实测结果'
doc.core_properties.author=''
doc.core_properties.created=datetime(2026,12,22,12,20)
doc.core_properties.modified=datetime(2026,12,22,12,20)
doc.save(out/'brief.docx')
