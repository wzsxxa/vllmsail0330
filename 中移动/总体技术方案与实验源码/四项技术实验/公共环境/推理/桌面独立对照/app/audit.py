"""Join the user-side trace and scorer only when both are finished. Keep timings and action kinds, remove screen, text and tool inputs."""
from pathlib import Path
import hashlib,collections,json,sys,re,os
source=Path('raw/desktop')
desk=Path('app/desk/out')
out=Path('raw/visits')
def dig(b):return hashlib.sha256(b).hexdigest()
def rd(p):return json.loads(p.read_text())
def audit(tags=None):
    out.mkdir(exist_ok=True)
    inputs={r['id']:r for file in ('selection','transfer')for r in rd(source/(file+'.json'))['cases']}
    count=0;scored=0
    for file in sorted(source.glob('*.score.jsonl')):
        tag=file.name[:-12]
        if tag in ('untouched','unopened')or tags and tag not in tags:continue
        scored+=1
        records=sorted(list(map(json.loads,file.read_text().splitlines())),key=lambda x:x['id'])
        kept=[]
        assert len(records)==len({r['id']for r in records})
        for r in records:
            uid=r['id'];dest=desk/tag/uid;f=dest/'done.json';data=rd(f)
            assert r['test']==tag==data['run'] and data['id']==uid
            assert data['domain']==r['domain']==inputs[uid]['domain']
            assert data['inhash']==inputs[uid]['sha256']
            assert r['sha256']==data['outhash']==dig((dest/inputs[uid]['name']).read_bytes())
            assert r['score']in (0.,1.)
            x={k:v for k,v in data.items()if k not in ('trace','trace_id')}
            x.update(score=int(r['score']),judge_sec=r['judge_sec'],steps=[],receipt=dig(f.read_bytes()),file_score=r.get('file_score'))
            for v in data['trace']:
                use=v['usage']
                y={k:v[k]for k in ['i','image_sha','image_bytes','capture_s','prep_s','model_s','finish','execute_s','round_s','one_by_one','permitted','observed_width','restored']if k in v}
                y.update(reuse=bool(v.get('reuse')),malformed=bool(v.get('invalid')),ih=use['prompt_tokens'],oh=use['completion_tokens'],ops=[],resp=dig(v['response'].encode()))
                if y['malformed']:
                    b=v['response'].strip().removeprefix(chr(96)*3+'json').strip().strip(chr(96)).strip()
                    try:obj=json.loads(b)
                    except json.JSONDecodeError as err:y['malformed_type']='no_array' if not b.startswith('[')else 'broken_array'
                    else:
                        assert type(obj)!=list or not obj
                        y['malformed_type']='empty_or_not_list'
                for op in v['actions']:
                    cmd=op['cmd']
                    sig=cmd[0] if type(cmd)==list and cmd and type(cmd[0])==str and re.fullmatch(r'[a-zA-Z_]{1,28}',cmd[0])else 'invalid'
                    y['ops'].append(dict(tool=sig,err=bool(op['error']),elapsed=op['elapsed']))
                x['steps'].append(y)
            assert x['htoks']==sum(y['ih']for y in x['steps']) and x['otoks']==sum(y['oh']for y in x['steps'])
            assert x['rounds']==len(x['steps']) and x['nops']==sum(len(y['ops'])for y in x['steps'])
            for n,k in [('model_s','model_s'),('img_s','prep_s'),('exec_s','execute_s')]:assert abs(x[n]-sum(y[k]for y in x['steps']))<.00001
            kept.append(x);count+=1
        text=''.join(json.dumps(x,sort_keys=True,separators=(',',':'))+'\n'for x in kept)
        (out/(tag+'.jsonl')).write_text(text)
    print('Verified saved files, score joins, token/turn accounting',scored,count)
if __name__=='__main__':audit(sys.argv[1:])
