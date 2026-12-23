"""Independent read-back of the local office outputs in a separate Python environment.

Run AFTER the model has returned and closed its desktop documents. Use the original
OSWorld evaluator sources, without any service, screenshots, generated text, or agent.
A file with no matching action must still go through the fixed file scorer. Preserve
the experiment's separate treatment of an explicit 'unsupported' instruction.
"""
from pathlib import Path
import argparse, contextlib, json, hashlib, sys, io, logging
import judge as j


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def source_files():
    j.mods['libreoffice_impress']=j.metric('slides')
    pool=j.manifest['cases']+json.loads((j.dat/'transfer.json').read_text())['cases']
    assert len(pool)==len({r['id']for r in pool})==91
    return {r['id']:r for r in pool}


def verify(p,catalog):
    folder=Path('app/desk')
    name=p.name.removesuffix('.score.jsonl')
    data=list(map(json.loads,p.read_bytes().splitlines()))
    assert data and len(set(t['id']for t in data))==len(data)
    roll=[]
    skipped=0
    for row in data:
        r=catalog[row['id']]
        assert row['test']==name and row['domain']==r['domain']
        sample=folder/'source'/r['id']/r['name']
        assert j.digest(sample)==r['sha256']
        if name in ('untouched','unopened'):
            path=sample
            refused=False
        else:
            run=folder/'out'/name/r['id']
            meta=json.loads((run/'done.json').read_text())
            path=run/r['name']
            assert meta['inhash']==r['sha256'] and meta['outhash']==row['sha256']
            refused=meta['status']=='unsupported'
        assert j.digest(path)==row['sha256']
        # This call is independent of the assisted workflow's exit status.
        with contextlib.redirect_stdout(io.StringIO()):
            score,parts=j.score(r,path)
        assert j.digest(path)==row['sha256']
        if 'file_score' in row: assert row['file_score']==score
        if refused and 'file_score' not in row:
            skipped+=1
            assert row['components']==[]
        else:
            assert parts==row['components'],(name,row['id'],parts,row['components'])
        counted=0 if refused else score
        assert counted==row['score'],(name,row['id'],counted,row['score'])
        roll.append([row['id'],row['sha256'],score,counted,refused,parts])
    return dict(name=name,n=len(roll),files_passed=sum(z[2]for z in roll),passed=sum(z[3]for z in roll),
                early_stops=sum(z[4] for z in roll),initial_not_scored=skipped,
                original_scores=j.digest(p),results=digest(roll),
                file_only=[z[0]for z in roll if z[2]!=z[3]])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pattern',action='append',help='only matching measurement names')
    parser.add_argument('--save',type=Path)
    args=parser.parse_args()
    if not __debug__: raise RuntimeError('Please keep Python assertions enabled')
    related={p for glob in (args.pattern or ['*']) for p in j.dat.glob(glob+'.score.jsonl')}
    assert related
    logging.disable(logging.DEBUG)
    catalog=source_files()
    source={m:j.digest(j.base/(m+'.py'))for m in ('utils','docs','table','slides')}
    results=[]
    for file in sorted(related):
        x=verify(file,catalog)
        print(x['name'],x['n'],x['passed'],x['files_passed'],flush=True)
        results.append(x)
    totals={f:sum(z[f]for z in results)for f in ('n','passed','files_passed','early_stops','initial_not_scored')}
    print('verified',len(results),totals,flush=True)
    if args.save:
        with args.save.open('x') as f:
            json.dump(dict(version=sys.version.split()[0],evaluators=source,measurements=results,totals=totals),f,indent=2)
            f.write('\n')
if __name__=='__main__':main()
