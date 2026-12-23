"""A post-run, read-only check of formula errors, reference anchors and successful edit destinations.
Only ranges and counts are retained. The planner has no access to the audit.
"""
from collections import Counter
from pathlib import Path
from openpyxl import load_workbook
from audit import source,rd,desk,dig
import sys,re,json
def run(tags):
    cases=rd(source/'selection.json')['cases']
    out=[]
    for name in tags:
        for prefix in ['7e429b8d','b21acd93','abed40dc','4172ea6e']:
            r,=[v for v in cases if v['id'].startswith(prefix)]
            t=desk/name/r['id']
            done=rd(t/'done.json')
            assert done['outhash']==dig((t/r['name']).read_bytes())
            score,=[x for x in map(json.loads,(source/(name+'.score.jsonl')).read_text().splitlines())if x['id']==r['id']]
            assert score['sha256']==done['outhash']
            steps=[a for x in done['trace']for a in x['actions']]
            feedback=[a['result'] for a in steps]
            kinds=Counter(a['cmd'][0]if a['cmd']and isinstance(a['cmd'][0],str)else'invalid'for a in steps)
            record=dict(id=r['id'],run=name,hash=done['outhash'],score=score['score'],nsteps=len(steps),result=done['status'],rounds=done['rounds'],actions=kinds,
              rollback=sum('fill rolled back' in x for x in feedback),no_op=sum('select the full destination' in x for x in feedback),
              transition=sum(' selection [' in x for x in feedback),error_count=sum(bool(a['error'])for a in steps))
            if prefix=='b21acd93':
                from docx import Document
                p=Document(t/r['name'])
                record['paragraph_spacing']=[q.paragraph_format.line_spacing for q in p.paragraphs]
                record['spacing_calls']=[x['cmd'][1]for x in steps if len(x['cmd'])>=2 and x['cmd'][0]=='spacing'and isinstance(x['cmd'][1],(int,float))]
            else:
                col={'7e429b8d':'F','abed40dc':'D','4172ea6e':'C'}[prefix]
                a,b=(load_workbook(t/r['name'],data_only=mode).active for mode in (False,True))
                ranges=[]
                for c in a[col][1:]:
                    if c.data_type=='f'and'VLOOKUP'in c.value:
                        rg=re.search(r'(\$?A\$?\d+:\$?B\$?\d+)',c.value)
                        if rg:ranges.append([c.coordinate,rg[1]])
                record.update(column=col,errors=sum(c.data_type=='e'for c in b[col][1:]),ranges=ranges,
                   nonempty=sum(c.value is not None for c in a[col][1:]),formulas=sum(c.data_type=='f'for c in a[col][1:]))
            out.append(record)
    return out
if __name__=='__main__':
    tags=sys.argv[2:]
    out=run(tags)
    assert sys.argv[1].isalnum()
    (source/(sys.argv[1]+'.json')).write_text(json.dumps(out,ensure_ascii=False,indent=1))
    for v in out:
        print(v['run'],v['id'][:8],int(v['score']),v['result'],v['rounds'],v['nsteps'],v['rollback'],v.get('errors'),v.get('formulas'))
