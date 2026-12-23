"""Examine only formula locations, non-empty counts and error addresses of the paired Calc outputs.
Never export the cells' text or underlying reference document.
"""
from pathlib import Path
import json,hashlib,re
from openpyxl import load_workbook
from audit import rd,dig,source,desk
rows=rd(source/'selection.json')['cases']
out=[]
for pfx,col in [('4172ea6e','C'),('7e429b8d','F'),('a9f325aa','C'),('abed40dc','D')]:
    doc,=[r for r in rows if r['id'].startswith(pfx)]
    for t in ('proofA_ref','proofA_opt'):
        d=desk/t/doc['id'];meta=rd(d/'done.json')
        f=d/doc['name']
        assert dig(f.read_bytes())==meta['outhash']
        a,b=[load_workbook(f,data_only=mode).active for mode in (False,True)]
        cells=a[col][1:];errs=[el.coordinate for el in b[col][1:]if el.data_type=='e']
        used=[c.coordinate for c in cells if c.value is not None]
        forms=[c.coordinate for c in cells if c.data_type=='f']
        ranges=[(c.coordinate,re.search(r'(\$?A\$?\d+:\$?B\$?\d+)',c.value)[1])for c in cells if c.data_type=='f' and 'VLOOKUP' in c.value]
        out.append(dict(run=t,id=doc['id'],sha256=meta['outhash'],column=col,filled=used,errors=errs,formulas=forms,lookup_ranges=ranges))
(source/'range_checks.json').write_text(json.dumps(out,ensure_ascii=False,indent=1)+'\n')
print([(x['id'][:8],len(x['filled']),len(x['formulas']),len(x['errors']))for x in out])
