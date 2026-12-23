"""File-only marks for the six fixed replays. All scoring takes place after closing Office."""
from pathlib import Path
import json,sys,re,hashlib
from docx import Document
import judge as j
from command_set import cases

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(key):
    assert re.fullmatch(r'review[a-f0-9]{16}',key)
    j.mods['libreoffice_impress']=j.metric('slides')
    pool=j.manifest['cases']+json.loads((j.dat/'transfer.json').read_text())['cases']
    desk=Path('app/desk')
    folder=desk/key
    rows=json.loads((folder/'commands.json').read_text())
    index=cases()
    assert [(q['ix'],q['arm'])for q in rows]==[(ix,a)for ix in range(len(index))for a in (0,1)]
    for row in rows:
        ix=row['ix']
        prefix,origin,cmds=index[ix]
        assert row['id'].startswith(prefix) and origin==row['origin'] and cmds==row['commands']
        r,=[t for t in pool if t['id']==row['id']]
        assert r['sha256']==row['inhash']
        log=desk/'out'/origin/r['id']/'done.json'
        row['trace_receipt']=None
        if log.is_file():
            seq=[[a['cmd']for a in step['actions']]for step in json.loads(log.read_text())['trace']]
            if seq==cmds:row['trace_receipt']=sha(log)
        target=folder/(str(ix)+'-'+str(row['arm']))/r['name']
        assert row['outhash']==sha(target)
        score,points=j.score(r,target)
        row.update(file_score=score,components=points)
        if prefix=='b21acd93':
            row['spacing']=[p.paragraph_format.line_spacing for p in Document(target).paragraphs]
        print(ix,prefix,row['mode'],row['statuses'],row['saved'],row.get('spacing'),score,bool(row['trace_receipt']))
    (j.dat/'command_replay.json').write_text(json.dumps(rows,indent=1)+'\n')
if __name__=='__main__':main(sys.argv[1])
