from pathlib import Path
from docx import Document
from docx.oxml.ns import qn
from lxml import etree as E
from docx.text.paragraph import Paragraph
from docx.table import Table
from collections import Counter
import os,zipfile,re
root=Path(os.environ['ROOT'])
file=next((root/'文档').glob('*公式*.docx'))
d=Document(file)
def light(x):return re.sub(r' xmlns:[\w]+="[^"]*"','',E.tostring(x,encoding='unicode'))
ns=d._element.nsmap
def fulltxt(elem):return ''.join([i.text or '' for i in elem.iter() if i.tag in (qn('w:t'),qn('m:t'))])
ps={}
headers=[];tpl=[];eq=[];fig=[];tbl=[];runs=[];allpars=[]
for i,p in enumerate(d._element.body.iterchildren()):
 if p.tag==qn('w:p'):
  pa=Paragraph(p,d)
  style=pa.style.name;txt=fulltxt(p)
  if p.xpath('.//m:oMath'):
   eq.append(pa);sty='E'+str(len(eq))
  elif p.xpath('.//w:drawing'):
   fig.append(pa);sty='F'+str(len(fig))
  else:sty=style
  if style.startswith('Heading'):headers.append((i,style,txt))
  ps[i]=pa
  allpars.append((i,sty,txt))
  runs.append((i,sty,txt))
 elif p.tag==qn('w:tbl'):
  t=Table(p,d);tbl.append(t)
  runs.append((i,'T'+str(len(tbl)),t.cell(0,0).text))
if __name__=='__main__':
 print('doc',len(d.sections),len(headers),len(eq),len(fig),len(tbl))
 print('styles',Counter(pa.style.name for pa in d.paragraphs))
 print('chars',sum(map(len,[x for i,s,x in allpars])),sum(len(c.text) for t in tbl for r in t.rows for c in r.cells))
 print('fonts',[(n,len(zipfile.ZipFile(file).read(n)))for n in zipfile.ZipFile(file).namelist()if 'fonts/'in n][:4])
 print('section',light(d.sections[0]._sectPr))
 for line in runs[:20]:print(line[0],line[1],line[2][:42])
 print('eqs')
 for i,sty,t in runs:
  if re.fullmatch('E[0-9]+',sty):print(i,sty,t)
 Path('source.txt').write_text('\n'.join(f'{i} {s} {t}' for i,s,t in runs))
 Path('tables.txt').write_text('\n'.join(f'T{j} '+str([int(c.width/635) for c in t.columns])+'\n'+'\n'.join('|'.join(c.text for c in r.cells)for r in t.rows) for j,t in enumerate(tbl,1)))
