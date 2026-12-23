"""Load the chapter's neutral, content-free Word style samples."""
from pathlib import Path
from docx import Document
from docx.oxml.ns import qn
from lxml import etree as E
from docx.text.paragraph import Paragraph
from docx.table import Table
from collections import Counter
import os,zipfile,re
d=Document(Path(__file__).with_name('styles.docx'))
def fulltxt(elem):return ''.join([i.text or '' for i in elem.iter() if i.tag in (qn('w:t'),qn('m:t'))])
ps=dict(zip((0,1,4,11,12),d.paragraphs[:5],strict=True))
fig=d.paragraphs[5:6];eq=d.paragraphs[6:7]
table_style=d.tables[0]
