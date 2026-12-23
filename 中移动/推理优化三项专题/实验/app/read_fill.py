"""Read only already-saved Calc files to distinguish filling before and after writing.
All measurements are post hoc. No model inputs, text, or formula values are exported.
"""
from pathlib import Path
from openpyxl import load_workbook
import json,hashlib

def signature(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def result(tag,code='a9f325aa'):
    case,=[json.loads(r)for r in Path('raw/visits',tag+'.jsonl').read_text().splitlines() if json.loads(r)['id'].startswith(code)]
    folder=Path('app/desk/out',tag,case['id'])
    receipt=folder/'done.json'
    assert signature(receipt)==case['receipt']
    run=json.loads(receipt.read_text())
    path,=[x for x in folder.glob('*.xlsx') if not x.name.startswith('~')]
    assert signature(path)==run['outhash']
    score,=[u for u in map(json.loads,Path('raw/desktop',tag+'.score.jsonl').read_text().splitlines()) if u['id']==case['id']]
    assert score['sha256']==run['outhash'] and score['score']==case['score']
    op=[a['cmd'][0]for step in run['trace']for a in step['actions']]
    assert all(k in ('select','set','fill_down','save')for k in op)
    plain=load_workbook(path,read_only=True)
    view=load_workbook(path,read_only=True,data_only=True)
    try:
        fields=[row[0]for row in plain.active.iter_rows(min_col=3,max_col=3,min_row=2,max_row=29)]
        cells=[row[0]for row in view.active.iter_rows(min_col=3,max_col=3,min_row=2,max_row=29)]
        assert len(cells)==len(fields)==28
        formulas=[c for c in fields if c.data_type=='f']
        return dict(run=tag,id=case['id'],receipt=case['receipt'],out=run['outhash'],sequence=op,rounds=run['rounds'],
          area='C2:C29',formula_count=len(formulas),nonempty=sum(c.value is not None for c in cells),
          errors=sum(c.data_type=='e'for c in cells),file_score=case['score'])
    finally:
        plain.close()
        view.close()

if __name__=='__main__':
    data=[result('scope'+g+'_'+arm)for g in 'AB'for arm in ('raw','ui','limit','joint')]
    f=Path('raw/desktop/fill_check.json')
    serialized=json.dumps(data,indent=1)+'\n'
    if f.exists():assert serialized==f.read_text()
    else:f.write_text(serialized)
    for r in data:print(r['run'],r['formula_count'],r['nonempty'],r['errors'],r['file_score'])
