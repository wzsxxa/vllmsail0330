from pathlib import Path
import os,sys,zipfile,shutil,json,re,io
from lxml import etree as E
import pymupdf
from PIL import Image
from docx.oxml.ns import qn
folder=Path(sys.argv[1])
z=Path(sys.argv[2])
z.mkdir(exist_ok=True)
source=folder/'chapter.docx'
doc=pymupdf.open(folder/'chapter.pdf')
pdfdoc=doc[0].get_pixmap(matrix=pymupdf.Matrix(.55,.55))
with zipfile.ZipFile(source)as f:data={n:f.read(n)for n in f.namelist()}
data['docProps/thumbnail.jpeg']=pdfdoc.tobytes('jpeg',jpg_quality=89)
body=E.fromstring(data['word/document.xml'])
app=E.fromstring(data['docProps/app.xml'])
text=''.join(i.text or '' for i in body.iter()if i.tag in (qn('w:t'),qn('m:t')))
stats=dict(Pages=len(doc),Characters=len(re.sub(r'\s','',text)),CharactersWithSpaces=len(text),Paragraphs=len(list(body.iter(qn('w:p')))),Words=len(re.findall(r'[一-龥]|[A-Za-z0-9]+',text)))
for i in app:
 k=E.QName(i.tag).localname
 if k in stats:i.text=str(stats[k])
data['docProps/app.xml']=E.tostring(app,encoding='UTF-8',xml_declaration=True,standalone=True)
print(stats)
with zipfile.ZipFile(z/'chapter.docx','w',zipfile.ZIP_DEFLATED,compresslevel=8)as pack:
 for n,b in data.items():pack.writestr(n,b)
shutil.copy2(folder/'layout.json',z/'layout.json')
shutil.copy2(folder/'chapter.pdf',z/'chapter.pdf')
if len(sys.argv)>3:
 os.environ['Z']=str(z.resolve())
 import fontpack
 fontpack.main()
 (z/'chapter.editable.docx').replace(z/'chapter.docx')
