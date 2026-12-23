"""Read the post-run tool receipts. Retain action classes, observed counts and branch guards only."""
from pathlib import Path
import json,hashlib,re,sys
ALLOWED=frozenset(('show','set','font','size','bold','italic','underline','strike','color','align',
                    'spacing','background','rotate','center','fit','stretch','scale','move','zoom',
                    'fill','fill_down','fill_right','superscript','subscript','unhighlight','case'))
def summarize_row(row,record):
    data=record.read_bytes()
    assert hashlib.sha256(data).hexdigest()==row['receipt']
    original=json.loads(data)
    details=[];allowed=False;spent=False
    assert len(original['trace'])==len(row['steps'])
    for left,right in zip(original['trace'],row['steps']):
        assert len(left['actions'])==len(right['ops'])
        assert left['i']==right['i']
        acts=[]
        for a,b in zip(left['actions'],right['ops']):
            cmd=a['cmd'];result=a['result'];op=b['tool']
            blocked=result.startswith('protected prior setting:')
            v={'op':op,'blocked':blocked,'error':bool(a['error'])}
            assert v['error']==b['err']
            if original['domain']=='libreoffice_impress'and op=='color'and len(cmd)==4:
                number=type(cmd[2])==int
                v['scope']='all' if cmd[1]=='all'else 'page'
                v['target']='index'if number else 'role' if cmd[2] in ('title','text','body','image','all')else'other'
                n=re.search(r'changed (\d+)$',result)
                if n:v['targets']=int(n[1])
            acts.append(v)
        if 'restored'in left:
            assert left['restored']==allowed
            if allowed:spent=True
            allowed=(row['run'].endswith(('_joint','_focus','_safe')) and left['one_by_one']and bool(acts) and
                    all(not v['error']and not v['blocked']and v['op']!='stop'for v in acts))
            if row['run'].endswith('_safe'):
                allowed=allowed and not spent and len(acts)==1 and acts[0]['op'] in ALLOWED
        details.append(acts)
    return dict(run=row['run'],id=row['id'],receipt=row['receipt'],effects=details)
def run(tag):
    assert tag.isalnum()
    base=Path('raw/desktop')
    labels=sorted({x[0]for x in json.loads((base/(tag+'.json')).read_bytes())})
    events=[]
    for key in labels:
        visits=Path('raw/visits')/(key+'.jsonl')
        for row in map(json.loads,visits.read_bytes().splitlines()):
            detail=summarize_row(row,Path('app/desk/out')/key/row['id']/'done.json')
            if (any('targets'in act or act['blocked']for group in detail['effects']for act in group)
                or row.get('used_one_by_one',False)):
                events.append(detail)
    path=base/(tag+'.effects.jsonl')
    with path.open('x')as f:
        for event in events:print(json.dumps(event,separators=(',',':')),file=f)
    print('verified guards',tag,'records with target counts, conflicts or fallback',len(events))
if __name__=='__main__':run(sys.argv[1])
