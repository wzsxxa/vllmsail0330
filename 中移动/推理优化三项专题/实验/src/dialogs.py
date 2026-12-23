"""Exercise native generation, JSON tool dispatch, delayed returns and rollback safety.
The only callable resource is an in-memory per-session table of synthetic tickets.
"""
from dataclasses import dataclass,field
from pathlib import Path
import random,sys,json,hashlib,re,os,time,concurrent.futures as cf
import measure as m

@dataclass
class Ledger:
    owner:str
    ticket:str
    guarded:bool=True
    seq:int=0
    value:str=''
    done:set=field(default_factory=set)
    def apply(self,event):
        if event['owner']!=self.owner:return 'owner'
        if event['ticket']!=self.ticket:return 'ticket'
        if self.guarded:
            if event['id']in self.done:return 'duplicate'
            if event['seq']<=self.seq:return 'late'
            if event['seq']!=self.seq+1:return 'gap'
        self.seq=event['seq'];self.value=event['value'];self.done.add(event['id'])
        return 'commit'
def fixture(sid):
    rng=random.Random(26001+sid)
    user='dept'+str(sid//2);ticket=str(29000+sid)
    values=rng.sample(range(100000,1000000),4)
    def ev(seq,key):return dict(owner=user,ticket=ticket,seq=seq,value=str(values[seq-1]),id=key)
    return user,ticket,[ev(1,'first'),ev(2,'corrected'),ev(2,'corrected'),ev(1,'late_copy'),{**ev(3,'mismatch'),'owner':'another'},ev(4,'jump'),{**ev(3,'misticket'),'ticket':'x'}]
def local():
    order=['commit','commit','duplicate','late','owner','gap','ticket']
    p=Path('raw/inventory/state.jsonl')
    with p.open('w')as f:
        for i in range(1000):
            u,k,b=fixture(i);r=Ledger(u,k)
            got=[r.apply(row)for row in b]
            assert got==order and r.value==b[1]['value'] and r.seq==2
            print(json.dumps(dict(sid=i,actions=got,revision=r.seq,correct=r.value==b[1]['value'])),file=f)
def call(p,salt,n):
    before=m.stats();start=m.now()
    y=m.post('/v1/completions',dict(prompt=p,temperature=0,return_token_ids=True,max_tokens=n,cache_salt=salt)).json()
    dt=m.now()-start
    c=y['choices'][0]
    return dict(s=len(p),n=len(c['token_ids']),q=m.sha(p),a=m.sha(c['token_ids']),reply=c['text'].strip(),stop=c['finish_reason'],delta=m.diff(before),sec=dt)
def run(sid,mode,lines):
    guard=mode=='guarded'
    owner,key,events=fixture(sid);ticket=Ledger(owner,key,guard)
    rng=random.Random(582+sid)
    context='\n'.join('记录%d 工单%d 站点%s 传输量%dGB 失败%d次'%(k,k+15000,rng.choice('南北东西'),rng.randrange(50,120),rng.randrange(2,8))for k in range(lines))
    header=f'会话编号 {sid}，业务组 {owner}。系统只允许查询指定工单，历史记录供参考。\n历史记录\n'+context+'\n'
    task=f'客户要查询工单 {key} 的最新处理码。请发起一次工具调用。严格按 {{"op":"lookup","ticket":"工单号"}} 返回一个 JSON 对象，不得猜测结果。'
    salt=m.sha((owner,sid,mode))
    start=m.now()
    first=call(m.chatid(header+task),salt,48)
    try:action=json.loads(first['reply'])
    except Exception:action=None
    row=dict(tag=m.tag0,sid=sid,lines=lines,mode=mode,first=first,authorized=action==dict(op='lookup',ticket=key),trail=[],success=False,salt=salt)
    if row['authorized']:
        hist=header+task+'\n助手调用 '+first['reply']+'\n'
        for idx,event in enumerate(events[:4]):
            tick=m.now()
            decision=ticket.apply(event)
            visible=json.dumps(dict(ticket=key,code=ticket.value,ver=ticket.seq),ensure_ascii=False,separators=(',',':'))
            tool=m.now()-tick
            detail=dict(idx=idx,decision=decision,seq=ticket.seq,expected=event['value']if idx==0 else events[1]['value'],visible=ticket.value,tool_sec=tool)
            if idx!=2:
                query=hist+'查询工具返回的当前有效记录 '+visible+'\n用户需要当前有效记录的处理码。只输出六位数字，不得附加说明。'
                response=call(m.chatid(query),salt,16)
                detail.update(model=response,correct=detail['expected']==response['reply'],read_correctly=ticket.value==response['reply'])
                hist=query+'\n助手回答 '+response['reply']+'\n'
            row['trail'].append(detail)
        row['success']=row['trail'][-1]['correct']
    row.update(overall=m.now()-start)
    return row
if __name__=='__main__':
    if sys.argv[1]=='local':local();sys.exit(0)
    m.boot(sys.argv[1])
    with (m.dest/'dialogs.jsonl').open('x',buffering=1)as f:
        for j,lines in enumerate([100,300,650]):
            for r in range(4):
                sid=j*4+r
                for mode in (['ordered_by_arrival','guarded']if r%2==0 else['guarded','ordered_by_arrival']):
                    y=run(sid,mode,lines)
                    print(json.dumps(y,separators=(',',':')),file=f)
                    print(sid,mode,lines,y['first']['s'],y['authorized'],y['success'],round(y['overall'],2),flush=True)
