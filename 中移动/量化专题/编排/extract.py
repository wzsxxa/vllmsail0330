"""Create a ten-page reader's selection from the verified 72-page PDF."""
from pathlib import Path
import pymupdf as pdf,os,json
from fontpack import get_font
z=Path(os.environ["Z"])
d=pdf.open(z/'chapter.review.pdf')
idx=json.loads((z/'chapter.json').read_text())
new=pdf.open()
ps=[1,14,21,26,38,50,55,60,65,70]
for i in ps:new.insert_pdf(d,from_page=i-1,to_page=i-1,links=False,annots=False)
new.set_metadata(dict(title='第十六章 INT8/INT4 量化适配与推理优化方案 | 选页',author='技术方案编制'))
new.set_toc([[1,str(n)+'   '+idx[str(n)]['title'],j+1]for j,n in enumerate(ps)])
new.set_page_labels([{'startpage':j,'style':'D','firstpagenum':n}for j,n in enumerate(ps)])
p=new[0]
p.add_redact_annot(pdf.Rect(387,61,535,82),fill=(1,1,1));p.apply_redactions()
msg='选页预览    /    保留原页码'
ff=z/'sample_header.otf';ff.write_bytes(get_font('Noto Sans CJK SC','Bold',msg,True))
font=pdf.Font(fontfile=str(ff))
p.insert_text((531.2-font.text_length(msg,fontsize=9.5),77),msg,fontsize=9.5,fontname='Preview',fontfile=str(ff),color=(6/255,109/255,114/255))
new.set_pagemode('UseOutlines')
target=z/'chapter.sample.pdf'
new.save(target,garbage=4,deflate=True)
new.close()
with pdf.open(target)as f:
    assert len(f)==len(ps)==len(f.get_toc())
    for k,i in enumerate(ps):
        assert f[k].get_label()==str(i) and f[k].get_text().strip().split('/ 72')[0]
        assert ''.join(idx[str(i)]['title'].split()) in ''.join(f[k].get_text().split())
        assert not f[k].get_links()
    assert '选页预览' in f[0].get_text() and '规范与证据索引'not in f[0].get_text()
    print('Selected pages',ps)
