"""Count guarded edits only after evaluation, without retaining any document contents."""
from pathlib import Path
import json,hashlib,sys,collections
root=Path('raw/desktop')
outputs=Path('app/desk/out')
def run(tag):
    visits=[json.loads(v)for v in Path('raw/visits',tag+'.jsonl').read_bytes().splitlines()]
    assert len(visits)==91
    aggregate=[]
    for visit in visits:
        uid=visit['id']
        log=(outputs/tag/uid/'done.json').read_bytes()
        assert hashlib.sha256(log).hexdigest()==visit['receipt']
        private=json.loads(log)
        actions=[v for step in private['trace']for v in step['actions']]
        assert len(actions)==visit['nops']
        result=[v['result']for v in actions]
        selected=sum(x.startswith('role resolved:')for x in result)
        blocked=sum(x.startswith('protected prior setting:')for x in result)
        unknown=sum('use show before' in x for x in result)
        reason='none'
        if visit.get('used_one_by_one'):
            reason='initial'if actions[0]['cmd']==['stop']else'page'
        if selected or blocked:assert tag.endswith(('_joint','_ui','_focus','_safe'))
        aggregate.append(dict(id=uid,run=tag,matched=selected,conflicts=blocked,foreign=unknown,reason=reason,receipt=visit['receipt'],score=visit['score']))
    out=root/(tag+'.rules.jsonl')
    out.write_text(''.join(json.dumps(x)+'\n'for x in aggregate))
    print(tag,sum(x['matched']for x in aggregate),sum(x['conflicts']for x in aggregate),collections.Counter(x['reason']for x in aggregate))
if __name__=='__main__':
    for t in sys.argv[1:]:run(t)
