"""Verify the saved zoom level and the submission reason using the completed task receipts."""
import json
from zipfile import ZipFile
from xml.etree import ElementTree as XML
from pathlib import Path
from casefields import sha
def zoom(path):
    with ZipFile(path)as doc:
        sheet=XML.fromstring(doc.read('xl/worksheets/sheet1.xml'))
        value=sheet.find('.//{*}sheetView')
        return int(value.get('zoomScale','100'))
def results():
    p=Path('app/desk')
    data=[]
    for tag in ('scope','check'):
        for letter in 'AB':
            for col in ('raw','joint'):
                label=tag+letter+'_'+col
                r,=[s for s in map(json.loads,Path('raw/visits',label+'.jsonl').read_bytes().splitlines())if s['id'].startswith('1334ca3e')]
                initial,=(p/'source'/r['id']).glob('*.xlsx')
                out=p/'out'/label/r['id']
                log=out/'done.json'
                final=out/initial.name
                assert (sha(initial),sha(final),sha(log))==(r['inhash'],r['outhash'],r['receipt'])
                raw=json.loads(log.read_bytes())
                assert raw['status']==r['status'] and raw['outhash']==r['outhash']
                prefix=[]
                for y,x in zip(raw['trace'],r['steps'],strict=True):
                    for act,op in zip(y['actions'],x['ops'],strict=True):
                        cmd=act.get('cmd',[])
                        assert cmd[0]==op['tool']
                        value=cmd[1] if len(cmd)==2 and cmd[0]=='zoom' and type(cmd[1])in (int,float) else None
                        prefix.append([op['tool'],value,op['err']])
                q={k:r[k]for k in ('run','id','receipt','inhash','outhash','status','score','file_score')}
                q.update(initial=zoom(initial),final=zoom(final),actions=prefix)
                data.append(q)
                print(label,q['initial'],q['final'],q['status'],q['score'],q['file_score'],prefix)
    return data
if __name__=='__main__':
    output=Path('raw/desktop/zoom_check.json')
    value=results()
    if output.exists():assert json.loads(output.read_bytes())==value
    else:output.write_text(json.dumps(value,ensure_ascii=False,indent=1)+'\n')
