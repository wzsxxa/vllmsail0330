"""Check two same-device service results without modifying either record."""
import argparse,json,sys
from pathlib import Path
import evidence as ev
def locate(raw):
    f=raw.resolve()
    if (f/'args.txt').is_file():return f
    if (f/'recipe.json').is_file():
        opts=json.loads((f/'recipe.json').read_text(encoding='utf-8'))
        new=f/'results'/('repeat_'+opts['preset'])
        if (new/'args.txt').is_file():return new
    raise ValueError('No complete service record at '+str(f))
def read(q,file):
    return json.loads((q/file).read_text(encoding='utf-8'))
def hashes(q):
    return sorted(x for x in (q/'args.txt').read_text(encoding='utf-8').splitlines()if '='not in x and x.strip())
def collect(a,b):
    before,after=locate(a),locate(b)
    A,B=map(str,(before,after))
    refs=[ev.settings(x)for x in (A,B)]
    d,e=refs
    ev.ck(before!=after,'same run')
    ev.ck(ev.hw(A)!='' and ev.hw(A)==ev.hw(B),'same physical card index required')
    ev.ck(len(hashes(before))==2 and hashes(before)==hashes(after),'checkpoint configuration mismatch')
    boot=[read(x,'startup.json')for x in (before,after)]
    ev.ck(all(x['started']and x['version']for x in boot)and boot[0]['version']==boot[1]['version'],'engine mismatch')
    for f in ['EXTENDED','PREFILL']:
        ev.ck(d.get(f,'')==e.get(f,''),'different scheduling budget')
    ev.ck(all(not x.get(k)for x in refs for k in ('CAP','SOLO','PROBE')),'use unsharded service runs')
    data=dict(base=d['RUN'],candidate=e['RUN'],card=ev.hw(A),version=boot[0]['version'],
              base_capacity=boot[0]['tokens'],candidate_capacity=boot[1]['tokens'],tasks={},speed=[],retrieval=None)
    for ds in ('ceval','gsm'):
        if all((p/(ds+'.jsonl')).exists()for p in (before,after)):
            s=ev.score(B,A,ds)
            ev.ck(s is not None,'incomplete '+ds+' task')
            data['tasks'][ds]={k:v for k,v in s.items()if k not in ('ref','tag')}
    if all((p/'retrieval.jsonl').exists() for p in (before,after)):
        x,y=[ev.rows(t+'/retrieval.jsonl')for t in (A,B)]
        total=36 if d.get('EXTENDED')else 72
        ev.ck(len(x)==len(y)==total,'incomplete retrieval')
        for i,j in zip(x,y):
            ev.ck((i['id'],i['prompt'],i['gold'])==(j['id'],j['prompt'],j['gold']),'different retrieval inputs')
            ev.ck(all(q['hit']==(q['pred']==q['gold'])for q in (i,j)),'retrieval labels')
        data['retrieval']=dict(total=total,before=sum(q['hit']for q in x),after=sum(q['hit']for q in y))
    ready=not d.get('WQ')and not d.get('TQ')and len(data['tasks'])==2
    for method in ('speed','quick'):
        if not all((p/(method+'.jsonl')).exists()for p in (before,after)):continue
        x,y=[ev.speed(t,method)for t in (A,B)]
        size=2 if method=='quick'else 3 if d.get('EXTENDED')else 6
        ev.ck(len(x)==size and set(x)==set(y),'different or incomplete workloads')
        for k in x:
            u,v=ev.event_stats(x[k]),ev.event_stats(y[k])
            gain=v['tps']/u['tps']-1
            passed=all(w['loss']<.01 for w in data['tasks'].values()) and v['tps']>=1.2*u['tps']
            judgement=('同时满足'if passed else'未同时满足') if ready and method=='speed'else'独立对照'
            data['speed'].append(dict(test=method,B=k[0],input=k[1],output=k[2],base=u,candidate=v,gain=gain,judgement=judgement))
    ev.ck(data['tasks']or data['speed'] or data['retrieval'],'no matched tests')
    return data
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('baseline',type=Path);p.add_argument('candidate',type=Path)
    p.add_argument('--json',type=Path,help='optional NEW report file')
    a=p.parse_args();d=collect(a.baseline,a.candidate)
    if a.json:
        with a.json.open('x',encoding='utf-8')as h:json.dump(d,h,ensure_ascii=False,indent=2)
    print('基线',d['base'],'实测',d['candidate'],'设备',d['card'])
    print('报告缓存词元',d['base_capacity'],'→',d['candidate_capacity'])
    for k,v in d['tasks'].items():
        print(k,v['before'],'→',v['after'],'共',v['N'],'题，纠正',v['corrected'],'失分',v['broken'],'相对损失',f'{v["loss"]:.3%}')
    if d['retrieval']:
        r=d['retrieval'];print('检索命中',r['before'],'→',r['after'],'共',r['total'])
    for r in d['speed']:
        print(f'B={r["B"]}, {r["input"]} → {r["output"]}    {r["base"]["tps"]:.3f} → {r["candidate"]["tps"]:.3f} token/s   {r["gain"]:+.2%}    {r["judgement"]}')
if __name__=='__main__':
    try:main()
    except (OSError,ValueError,KeyError)as exc:sys.exit('Cannot compare: '+str(exc))
