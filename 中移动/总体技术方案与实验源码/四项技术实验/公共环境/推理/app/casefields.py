"""Inspect the two office tasks lost in the first small-model trial.

Only structured targeting arguments from the closed task logs are exported. A value
outside the small vocabulary is shown as 'other'. The agent never imports this module.
"""
import re, hashlib, json, sys
from pathlib import Path

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def code(item):
    if isinstance(item,bool) or type(item) is int and 0<=item<1001:
        return item
    if type(item) is str and (item in ['asc','desc','ascending','descending','yellow','text','body','all','title','FFFF00','ffff00'] or
        re.fullmatch('[A-Z]{1,2}[1-9][0-9]{0,2}(?::[A-Z]{1,2}[1-9][0-9]{0,2})?',item)):
        return item
    return 'other'

def page_style(path):
    from zipfile import ZipFile
    from xml.etree import ElementTree as ET
    with ZipFile(path)as z:
        slide=ET.fromstring(z.read('ppt/slides/slide5.xml'))
    color=[];names=[];shapes=0
    for sp in slide.findall('.//{*}sp'):
        if not ''.join(sp.itertext()).strip():continue
        shapes+=1
        color.extend((v.get('val') or '').lower() for v in sp.findall('.//{*}rPr/{*}solidFill/{*}srgbClr'))
        names.extend(v.get('typeface') for v in sp.findall('.//{*}rPr/{*}latin'))
    return {'shapes':shapes,'styles':len(color),'yellow_rgb':color.count('ffff00'),
        'yellow_face':names.count('yellow'),'color_digest':hashlib.sha256('|'.join(color).encode()).hexdigest()}

def fields(which,prefix):
    reg,=[r for r in map(json.loads,Path('raw/visits',which+'.jsonl').read_bytes().splitlines())if r['id'].startswith(prefix)]
    path=Path('app/desk/out')/which/reg['id']/'done.json'
    assert sha(path)==reg['receipt']
    logged=json.loads(path.read_bytes())
    assert logged['outhash']==reg['outhash'] and logged['inhash']==reg['inhash']
    assert logged['rounds']==reg['rounds']
    snapshot=[]
    for i,(t,s)in enumerate(zip(logged['trace'],reg['steps'],strict=True),1):
        for v,m in zip(t['actions'],s['ops'],strict=True):
            tool=m['tool']
            cmd=v.get('cmd')
            arguments=[]
            if tool in ('select','sort','font','color','show') and isinstance(cmd,list) and cmd[0]==tool:
                arguments=[code(x)for x in cmd[1:]]
            snapshot.append([i,tool,arguments,bool(m['err'])])
    assert reg['nops']==len(snapshot)
    result={**{k:reg[k]for k in ('id','run','receipt','inhash','outhash','rounds','score')},'actions':snapshot}
    if prefix=='57667013':
        original,=Path('app/desk/source',reg['id']).glob('*.pptx')
        saved=path.parent/original.name
        assert sha(original)==reg['inhash']and sha(saved)==reg['outhash']
        result.update(source_style=page_style(original),saved_style=page_style(saved))
    return result

def prepare(letters='AB'):
    data=[]
    for prefix in ('51b11269','57667013'):
        for lab in ('scope','check'):
            for letter in letters:
                for arm in ('raw','joint'):
                    data.append(fields(lab+letter+'_'+arm,prefix))
    return data

if __name__=='__main__':
    sample=prepare('A' if '--first'in sys.argv else 'AB')
    for x in sample:
        print(x['id'][:8],x['run'],x['score'],x['actions'])
    if '--first'not in sys.argv:
        result=Path('raw/desktop/transfer_arguments.json')
        blob=json.dumps(sample,ensure_ascii=False,indent=1)+'\n'
        if result.exists():assert result.read_text()==blob
        else:result.write_text(blob)
