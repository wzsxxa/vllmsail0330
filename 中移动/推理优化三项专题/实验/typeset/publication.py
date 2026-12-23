"""Inspect each Word file and its rendered PDF. Verify table cells under their own captions, destinations, fonts, pagination and completeness."""
from pathlib import Path
import sys,zipfile,json,re,collections,statistics,hashlib,uuid,io,math
import pymupdf as fitz
from lxml import etree as etree
from docx.oxml.ns import qn
from where import norm
from fontTools.ttLib import TTFont
def read(p):return json.loads(p.read_text())
def text(n):return ''.join(y.text or ''for y in n.iter(qn('w:t')))
def main(d,proof=False):
    d=Path(d)
    info=read(d/'inspect.json')
    items=info['items'];kind=collections.Counter(x['kind']for x in items)
    document=fitz.open(d/'chapter.pdf')
    archive=zipfile.ZipFile(d/'chapter.docx')
    assert not archive.testzip()
    body=etree.fromstring(archive.read('word/document.xml'))
    title=info['toc'][0][1]
    result={'title':title,'pages':len(document),'captions':kind['T']+kind['F']}
    failures=[]
    def check(flag,*message):
        if not flag:failures.append(list(message))
    check(not info['missing'],'flow',info['missing'][:5])
    printed=text(body)
    check(not re.search(r'[0-9],[0-9]{3}',printed),'thousands')
    check(not re.search(r'[:；：;]|词元|键值缓存|预填充|后续计划|待补|TODO|FIXME|[{}]{2}',printed),'language')
    def elements(name):return list(body.iter(qn(name)))
    def equal(name,label,number):
        result[label]=actual=len(elements(name))
        check(number==actual,label,actual,number)
    equal('w:drawing','figures',kind['F'])
    equal('w:tbl','tables',kind['T'])
    equal('m:oMath','equations',kind['E'])
    result.update(headings=1+kind['h2']+kind['h3'],paragraphs=kind['p'],body_characters=sum(len(norm(it['printed']))for it in items if it['kind']=='p'))
    check(info['toc']==document.get_toc(),'old-toc')
    check(result['headings']==len(document.get_toc()),'headings')
    marks=set(k.get(qn('w:name'))for k in elements('w:bookmarkStart'))
    mark_text={z.get(qn('w:name')):text(z.getparent()) for z in elements('w:bookmarkStart')}
    check(len(marks)==len(elements('w:bookmarkEnd')),'word-bookmarks')
    ext=[];dest=[]
    links={r.get('Id'):r.get('Target')for r in etree.fromstring(archive.read('word/_rels/document.xml.rels'))if r.get('TargetMode')=='External'}
    for q in elements('w:hyperlink'):
        if q.get(qn('r:id')):
            url=links[q.get(qn('r:id'))]
            check(url.startswith('https://'),'external scheme')
            ext.append(url)
        else:
            name=q.get(qn('w:anchor'));dest.append(name)
            check(name in marks,'missing destination',name)
            if name in marks:check(norm(mark_text[name]).startswith(norm(text(q))),'mismatch',text(q),mark_text[name][:22])
    result.update(word_links=len(dest),external_sources=len(set(ext)),word_bookmarks=len(marks),font_files=0)
    if not proof:
        meta=etree.fromstring(archive.read('docProps/app.xml'))
        check(int(meta.findtext('{*}Pages'))==len(document),'count-pages')
        ft=etree.fromstring(archive.read('word/fontTable.xml'))
        fr={r.get('Id'):r.get('Target')for r in etree.fromstring(archive.read('word/_rels/fontTable.xml.rels'))}
        for node in ft:
            for ref in node:
                if not ref.get(qn('w:fontKey')):continue
                tag=uuid.UUID(ref.get(qn('w:fontKey'))).bytes[::-1]
                val=archive.read('word/'+fr[ref.get(qn('r:id'))])
                decoded=bytes(v^tag[i%16] for i,v in enumerate(val[:32]))+val[32:]
                with TTFont(io.BytesIO(decoded))as font:
                    check(len(font.getBestCmap())>10,'missing glyph table')
                result['font_files']+=1
        check(result['font_files']>=6,'word fonts')
    texts=[];figures=[];height=[];web=set();links_pdf=[];fonts=set()
    for i,page in enumerate(document,1):
        chunks=page.get_text('dict',flags=0)['blocks']
        seq=[s for b in chunks if b['type']==0 for l in b['lines']for s in l['spans']if s['text'].strip()]
        check(abs(page.rect.width-595.28)<2 and abs(page.rect.height-841.89)<2,'paper',i)
        foot=norm(''.join(s['text']for s in seq if s['bbox'][1]>=791))
        check(foot=='第'+str(i)+'页','page number',i,foot[:12])
        runs=[s for s in seq if s['bbox'][1]<791]
        texts.append(norm(''.join(s['text']for s in runs)))
        check(texts[-1] and '\ufffd'not in texts[-1],'blank or missing glyph',i)
        imgs=page.get_image_info()
        figures+=[i]*len(imgs)
        boxes=[s['bbox']for s in runs]+[s['bbox']for s in imgs]
        check(all(a>=40 and b>39 and c<556 and d0<=790 for a,b,c,d0 in boxes),'overflow',i)
        height.append(round(max(q[3]for q in boxes)))
        for v in page.get_links():
            if v['kind']==2:web.add(v['uri'])
            else:links_pdf.append((i,v))
        fonts|={m[0]for m in page.get_fonts()}
    check(set(ext)==web,'external links',len(web),len(set(ext)))
    for xref in fonts:check(len(document.extract_font(xref)[3])>0,'font not embedded',xref)
    check(figures==[it.get('p')for it in items if it['kind']=='F'],'figure and caption pages',figures,[it.get('p')for it in items if it['kind']=='F'])
    check(len(links_pdf)>=len(dest),'pdf links')
    tablecells=0
    for it,t in zip([x for x in items if x['kind']=='T'],elements('w:tbl'),strict=True):
        pos=it.get('p',0)
        rows=[[norm(text(c))for c in r.iter(qn('w:tc'))]for r in t.iter(qn('w:tr'))]
        check(rows==[[norm(x)for x in r]for r in it['rows']],'word-cells',it['key'])
        target=norm(it['printed'])+''.join(''.join(r)for r in rows)
        check(target in texts[pos-1],'table placement',it['key'],pos)
        tablecells+=sum(map(len,rows))
    for i,r in enumerate(items[:-1]):
        if r['kind']in ('h2','h3'):
            check(items[i+1].get('p')==r.get('p'),'orphaned heading',r['key'])
    for level,txt,pn in document.get_toc():
        check(norm(txt)in texts[pn-1],'title absent',txt[:24],pn)
    for p0,j in links_pdf:
        pn=j.get('page',-1)
        check(j.get('kind')==1 and 0<=pn<len(document),'broken link',p0,pn)
    result.update(word_table_cells=tablecells,pdf_fonts=len(fonts),pdf_links=len(links_pdf),pdf_body_bottom=[min(height[:-1]),max(height[:-1])],pdf_last_bottom=height[-1],
        issues=len(failures))
    print(title,result)
    if failures:
        print('issues',len(failures),failures[:12])
        return False
    if not proof:(d/'publication.check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    return True
if __name__=='__main__':
    ok=main(sys.argv[1],'proof'in sys.argv[2:])
    raise SystemExit(0 if ok else 1)
