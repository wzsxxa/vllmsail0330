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
 raw=(Path(os.environ['ROOT'])/'编排/fontpack.py').read_text()
 raw=raw.replace("    props=E.fromstring(files['docProps/app.xml'])","    props=E.fromstring(files['docProps/app.xml'])")
 raw=raw.replace("len(json.loads((z/'chapter.json').read_text()))","70")
 raw=raw.replace("v in E.fromstring(raw).iter(W+'t')if v.text","v in E.fromstring(raw).iter()if v.text and v.tag in (W+'t','{http://schemas.openxmlformats.org/officeDocument/2006/math}t')")
 raw=raw.replace("    types.insert(0,", "    if not any(v.get('Extension')=='odttf' for v in types):types.insert(0,")
 raw=raw.replace("if name and (z/name).is_file():return z/name,0","if name and (Path(os.environ.get('FONTDIR','.'))/name).is_file():return Path(os.environ.get('FONTDIR','.'))/name,0")
 raw=raw.replace("('Noto Sans CJK SC'", "('Noto Sans CJK SC'")
 raw=raw.replace("    files['docProps/app.xml']=xml(props)",'')
 exec(compile(raw,'fontpack.py','exec'),dict(__name__='__main__'))
 (z/'chapter.editable.docx').replace(z/'chapter.docx')
