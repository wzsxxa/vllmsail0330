import pymupdf as pdf,json,os,re
from pathlib import Path
z=Path(os.environ["Z"]);o=os.getenv("OUT","chapter")
idx=json.loads((z/(o+'.json')).read_text());d=pdf.open(z/(o+'.pdf'))
print("count",len(d))
for n,p in enumerate(d):
    bs=[b for b in p.get_text("blocks") if b[1]>48 and b[1]<787]
    tx=''.join(b[4] for b in bs)
    print(n+1,round(max((b[3] for b in bs),default=0)),len(tx),'+' if '依据   ' in tx or '依据 ' in tx[-180:] else '-', tx[:50].replace('\n',' '))
