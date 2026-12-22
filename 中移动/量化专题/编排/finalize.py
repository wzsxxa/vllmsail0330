"""Clean up the PDF outline, validate the final print layout and the corresponding Word XML."""
from pathlib import Path
import pymupdf as pdf
import zipfile,json,os,re,sys,collections
from lxml import etree as ET
from report import parts,starts
Z=Path(os.environ['Z'])
o=os.environ.get('OUT','chapter')
index=json.loads((Z/(o+'.json')).read_text())
pgcnt=len(index)
draft='--draft'in sys.argv
def require(x,m):
    if not x:raise ValueError(m)
require(pgcnt==72,'chapter index')
target=Z/(o+'.review.pdf')
with zipfile.ZipFile(Z/(o+'.docx'))as z:
    require(z.testzip()is None,'docx integrity')
    ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
        'wp':'http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing'}
    tree=ET.fromstring(z.read('word/document.xml'))
    def query(path):return tree.xpath(path,namespaces=ns)
    tables=len(query('//w:tbl'));charts=len(query('//wp:inline'))
    require(len(query('//w:tblHeader'))==tables,'table headings')
    require(len(query('//wp:inline/wp:docPr[@descr]'))==charts,'alt text count')
    require(len(query('//w:pageBreakBefore'))==71,'page break count')
    names=set(query('//w:bookmarkStart/@w:name'))
    require(len(names)==72 and all(n in names for n in query('//w:hyperlink/@w:anchor')),'word anchors')
    require(len(query('//w:hyperlink/@w:anchor'))==85,'internal links')
    for table in query('//w:tbl'):
        rr=table.xpath('w:tr',namespaces=ns)
        cc=[tr.xpath('w:tc',namespaces=ns)for tr in rr]
        require(len(set(len(r)for r in cc))==1 and len(rr)>1,'uneven table')
        for row in cc:
            for cell in row:require(''.join(cell.itertext()).strip(),'empty cell')
d=pdf.open(Z/(o+'.pdf'))
toc=d.get_toc();require(len(d)==72 and len(toc)==83,'pagination or headings')
for idx,(level,title,p)in enumerate(toc):
    spec=index[str(p)]
    if level==1:label='第十六章  '+spec['title']
    if level==2:
        section=max(j for j,start in enumerate(starts) if start<=p)
        label=f'16.{section}  '+parts[section]
    if level==3:label=spec['number']+'  '+spec['title']
    d.set_toc_item(idx,title=label)
meta=d.metadata
meta.update(title='第十六章　INT8/INT4 量化适配与推理优化方案',subject='总体技术方案（真武810E版）',keywords='量化、精度评估、端到端吞吐、分页注意力、真武810E')
d.set_metadata(meta)
d.set_pagemode('UseOutlines')
d.save(target,garbage=4,deflate=True)
d.close()
d=pdf.open(target)
require(len(d)==72,'printed count')
measure=[];internal=ext=0;texts=[]
def trim(t):return re.sub(r'\s+','',t)
for j,p in enumerate(d,1):
    text=p.get_text();texts.append(text);v=index[str(j)]
    require(trim(v['title'])in trim(text),'title '+str(j))
    require(trim(v['src'])in trim(text),'source '+str(j))
    require(trim(text).endswith(str(j)+'/72'),'footer '+str(j))
    require('量化适配与推理优化'in text,'header '+str(j))
    require('�'not in text and '□' not in text,'unresolved characters '+str(j))
    body=[b for b in p.get_text('blocks')if b[1]>=50 and b[1]<790]
    bot=max(b[3]for b in body)
    measure.append(dict(page=j,bottom=round(bot,2),chars=len(trim(text)),title=v['title']))
    if not draft:require(605<=bot<=772,'body height '+str(j)+' '+str(bot))
    # CJK line-end punctuation is allowed to hang by one em beyond the 532 point edge.
    require(all(55<b[0]and b[2]<546 for b in body),'side overflow '+str(j))
    anchors=[]
    for a in p.get_links():
        if a['kind']==1:anchors.append(a['page']+1);internal+=1
        elif a['kind']==2:
            ext+=1
            require(j==72 and a['uri'].startswith(('https://arxiv.org/abs/','https://github.com/')),'external URI')
        else:raise ValueError((j,a))
    if j==2:require(sorted(anchors)==sorted([3,14,18,26,35,42,49,57,63,14,65,69,70,71]),'index links')
    else:require(anchors==[2],'index return '+str(j))
require(ext==10 and internal==85,'PDF hyperlinks')
for needle in ('Qwen3.8-27B','Qwen2.5-7B-Instruct'):
    require(sum(s.count(needle)for s in texts)==1 and needle in texts[3],'named model '+needle)
for x in ['待核','待补','TODO','待测','后续计划','下一步','后续工作','待验证','待完善','计划开展','拟采用','：','；']:
    require(all(x not in s for s in texts), 'unexpected '+x)
for prefix,size in [('表',tables),('图',charts)]:
    seq=[int(x)for s in texts for x in re.findall('(?:^|\\n)'+prefix+r'\s*16[-–](\d+)\s',s)]
    require(seq==list(range(1,size+1)),prefix+' caption sequence '+str(seq))
# Text order matters for copied formulas as well as their appearance on the page.
import unicodedata
def extracted(s):return re.sub(r'[\s\u00ad\u200b]+','',unicodedata.normalize('NFKC',s))
w='{'+ns['w']+'}'
plain=[extracted(t)for t in texts]
pg=0;fragments=0
for node in tree.find(w+'body'):
    if node.find(w+'pPr/'+w+'pageBreakBefore')is not None:pg+=1
    items=[node]if node.tag==w+'p'else list(node.iter(w+'tc')) if node.tag==w+'tbl'else[]
    for item in items:
        val=extracted(''.join(t.text or ''for t in item.iter(w+'t')))
        if not val:continue
        require(val in plain[pg],('missing or reordered PDF text',pg+1,val[:64]))
        fragments+=1
require(pg==71 and fragments>2100,'Word / PDF text alignment')
summary=dict(pages=pgcnt,word_pdf_fragments=fragments,figures=charts,tables=tables,outlines=len(toc),internal=internal,external=ext,chars=sum(m['chars']for m in measure),
        lowest=min(x['bottom']for x in measure),highest=max(x['bottom']for x in measure))
print(summary)
(Z/(o+'.check.json')).write_text(json.dumps(dict(summary=summary,pages=measure),ensure_ascii=False,indent=1))

if not draft:
    doc=Z/(o+'.editable.docx')
    require(doc.is_file(),'run fontpack.py')
    with zipfile.ZipFile(doc) as source:
        require(source.testzip()is None,'final Word container')
        b={k:source.read(k)for k in source.namelist()}
    require(len([n for n in b if n.endswith('.odttf')])==11,'embedded fonts')
    with zipfile.ZipFile(Z/(o+'.docx'))as source:
        for name in ['document.xml','header1.xml','footer1.xml','styles.xml','_rels/document.xml.rels']:
            require(source.read('word/'+name)==b['word/'+name],'text/links property '+name)
    require(int(ET.fromstring(b['docProps/app.xml']).find('{*}Pages').text)==72,'Word page count')
    b['docProps/thumbnail.jpeg']=d[0].get_pixmap(matrix=pdf.Matrix(.55,.55)).tobytes('jpeg',jpg_quality=92)
    with zipfile.ZipFile(doc,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=7)as dst:
        for k,v in b.items():dst.writestr(k,v)
    with zipfile.ZipFile(doc)as docx:require(docx.testzip()is None,'final Word validation')
