"""Compare stale and snapshot-bound evidence retrieval for structured tickets.
All candidate windows derive only from the input. The external answer is accessed after inference.
"""
import measure as m,sys,json,re,time,hashlib
from sessions import bill,ask
from pathlib import Path
def experiment(seed):
    stale={};correct={}
    def prepare(p,sid):
        s=m.tok.decode(p,skip_special_tokens=True)
        find=re.search(r'\n工单号为 (\d+) 的处理码是多少？',s)
        key=find[1]
        lines=[x for x in s.splitlines()if re.fullmatch(r'\d+ \| [^|]+ \| \d+',x)]
        assert len(lines)==7300
        pairs=[i for i,x in enumerate(lines)if x.split(' | ')[0]==key]
        if len(pairs)!=1:raise RuntimeError('no unique match')
        z=pairs[0];seq='\n'.join(lines);snapshot=hashlib.sha256(seq.encode()).hexdigest()
        window='\n'.join(lines[max(0,z-8):z+9])
        part=(sid,key);index=(sid,key,snapshot)
        a=part in stale;b=index in correct
        stale.setdefault(part,window);correct.setdefault(index,window)
        return key,snapshot,seq,stale[part],correct[index],a,b
    with (m.dest/f'windows{seed}.jsonl').open('x',buffering=1)as f:
        for sid in range(3):
            for kind,turn,pos,p,expected in bill(0,7300,sid,seed):
                start=m.now();item=prepare(p,sid);dt=m.now()-start
                key,rev,full,cached,new,oldhit,vhit=item
                for path in (['stale','version']if seed!=998 else ['stale','version','tail']):
                    clip=cached if path=='stale'else new
                    q=f'以下每行依次是工单号、站点、处理码。答案只能是六位数字，不得解释。\n'
                    if path=='tail':q+=f'会话 {seed}-{sid}\n'+full+'\n以下是检索到的相关原始记录。\n'
                    q+=clip+f'\n工单号为 {key} 的处理码是多少？'
                    t=m.now();prompt=m.chatid(q);ans=ask(prompt);visit=m.now()-t
                    ans.update(mode=path,root=m.sha(p),snapshot=rev,sid=sid,seed=seed,pos=pos,turn=turn,task=kind,
                        evidence=m.sha(clip),stale=oldhit,version=vhit,prep=dt,total=visit+dt,hit=ans['answer']==expected,gold=expected)
                    print(json.dumps(ans,separators=(',',':')),file=f)
                    print(seed,sid,turn,path,ans['s'],ans['hit'],round(ans['total'],2),flush=True)
if __name__=='__main__':
    m.boot(sys.argv[1])
    for seed in [4942,998]:experiment(seed)
