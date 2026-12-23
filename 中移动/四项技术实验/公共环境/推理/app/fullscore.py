"""Score an explicitly complete 91 case panel. Also preserve file-only results after an explicit 'stop'."""
from pathlib import Path
from collections import Counter
import json,sys,time,hashlib
import judge as j
j.mods['libreoffice_impress']=j.metric('slides')
cases=j.manifest['cases']+json.loads((j.dat/'transfer.json').read_text())['cases']
assert len(cases)==91
for tag in sys.argv[1:]:
    results=[]
    for r in cases:
        dest=Path('app/desk/out')/tag/r['id']
        d=json.loads((dest/'done.json').read_text())
        p=dest/r['name']
        assert d['inhash']==r['sha256'] and j.digest(p)==d['outhash']
        start=time.perf_counter()
        file_score,components=j.score(r,p)
        sec=time.perf_counter()-start
        score=0. if d['status']=='unsupported' else file_score
        results.append(dict(id=r['id'],domain=r['domain'],test=tag,score=score,file_score=file_score,components=components,judge_sec=sec,sha256=d['outhash']))
    (j.dat/(tag+'.score.jsonl')).write_text(''.join(json.dumps(x)+'\n'for x in results))
    print(tag,len(results),Counter(x['score']for x in results),Counter(x['file_score']for x in results))
