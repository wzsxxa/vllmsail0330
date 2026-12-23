"""Freeze the 16 synthetic network logs and the order of the 32 selected rows in each task.
The original data are constructed without an accelerator or a language model.
"""
from pathlib import Path
from meter235 import records,kinds
import json
def assemble():
    cells=[]
    for sid in range(16):
        sheet,queries=records(sid)
        cells.append(dict(sheet=sid,readings=sheet,targets=dict(zip(kinds,queries,strict=True))))
    raw=(json.dumps(cells,ensure_ascii=False,separators=(',',':'))+'\n').encode()
    p=Path('raw/inventory/readingcards.json')
    p.parent.mkdir(exist_ok=True,parents=True)
    if p.exists():assert p.read_bytes()==raw
    else:
        with p.open('xb')as f:f.write(raw)
if __name__=='__main__':assemble()
