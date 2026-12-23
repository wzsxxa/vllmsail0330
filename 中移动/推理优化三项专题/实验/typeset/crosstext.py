"""Frozen comparison on a second backbone with the two-step path and unaltered GSM8K questions."""
from data import *

def hash_of(value):
    return hashlib.sha256(json.dumps(value,separators=(',',':')).encode()).hexdigest()

def trans_data(n,h):
    a,b=(f'x{n}{h}{k}' for k in 'rv')
    short=(h=='s')
    r,t=tag(a),tag(b)
    assert r['cards']==t['cards']==([12]if n==1 else[14,15])
    assert r['checkpoint']==t['checkpoint']
    assert (r['checkpoint']==tag('s_ref')['checkpoint'])==(not short)
    assert ('cworker.Fused'in t['cmd'])and not 'cworker.Fused'in r['cmd']
    assert '--spec'not in r['argv']and t['argv'][t['argv'].index('--spec')+1]=='2'
    assert (t['ts']<r['ts'])==((n==1)==short)
    for key in ('--max-num-seqs','--max-model-len','--max-num-batched-tokens','--dtype','--tensor-parallel-size'):
        assert t['cmd'][t['cmd'].index(key)+1]==r['cmd'][r['cmd'].index(key)+1]
    # Paired and natural-answer requests use the same GSM prompt byte sequence for each backbone.
    control=answers(a if short else 's_ref','gsm')
    groups=[]
    qids=None
    for code in (a,b):
        ticket=selected(code,'newticket');prefix=selected(code,'mathprefix')
        assert len(ticket)==30 and len(prefix)==20
        assert all(z['seed']==38887 for z in ticket)
        assert delta(ticket+prefix,'prefix_cache_hits_total')==0
        assert sum(len(z['rows'])for z in ticket+prefix)==170
        for x in ticket+prefix:
            assert x['b']==x['delta']['request_success_total']==len(x['rows'])
            assert math.isclose(x['b']*x['n']/x['sec'],x['tps'])
            for sample in x['rows']:
                assert hash_of(sample['ids'])==sample['a'] and len(sample['ids'])==sample['n']==x['n']
                assert sum(l for l,_ in sample['t'])==sample['n']
        expected=sorted(range(1,1320),key=lambda i:hash_of(('transfer-v1',i)))[:99]
        assert flat(fields(rows(code,'mathprefix'),'qids'))==expected
        assert all(len(x['qids'])==x['b']and x['n']==64 for x in prefix)
        assert all(u['q']==control[idx-1]['q'] and u['s']==control[idx-1]['s']for row in prefix for u,idx in zip(row['rows'],row['qids'],strict=True))
        ids=flat(fields(prefix,'qids'))
        if qids is None:qids=ids
        else:assert qids==ids
        assert len(ids)==len(set(ids))==90
        data=group(prefix,lambda y:y['b'])
        assert set(data)=={1,8} and all(fields(g,'rep')==list(range(10))for g in data.values())
        groups.append(data)
    blocks=[('工单',x,y)for x,y in zip(grouped(a,'newticket'),grouped(b,'newticket'),strict=True)]
    for size in (1,8):blocks.append(('GSM8K',groups[0][size],groups[1][size]))
    return a,b,blocks

def transfertables(d,ch):
    n={11:1,13:2}[ch]
    side=str(ch)
    notes=[]
    allcases=[]
    for h,term in [('l','主模型'),('s','较小模型')]:
        a,b,blocks=trans_data(n,h)
        cases=[]
        for kind,left,right in blocks:
            q=compare(left,right,kind)
            rate=acceptance(right)
            print(ch,term,q['key'],'tps',fmt(q['a']),fmt(q['b']),signedpct(q['gain']),'hits',sum(z>=.2 for z in q['rep']),'accept',fmt(rate['per'],3))
            if kind=='GSM8K':
                q['early']=[sum(z['eos']in t['ids']for z in g for t in z['rows']) for g in (left,right)]
                useful=[(x,y)for x,y in zip(left,right,strict=True) if not any(z['eos']in t['ids']for z in (x,y)for t in z['rows'])]
                assert useful
                recalculated=compare(*zip(*useful),kind)
                print('surviving batches',len(useful),'gain without early EOS',signedpct(recalculated['gain']),'per',fmt(rate['per'],3))
                print('eos',q['early'],'lengths',min(s['s']for z in left for s in z['rows']),max(s['s']for z in left for s in z['rows']))
            cases.append(q)
        allcases.append(cases)
        for f in ('gsm','ceval') if h=='s' else ():
            print('check',a,b,f,shift(a,b,f))
    for u,v in zip(*allcases,strict=True):
        assert u['key']==v['key']
        b,s,out,k=u['key']
        desc=f'{s} / {out}' if s else 'GSM8K / 64'
        notes.append([desc,b,fmt(u['a']),fmt(u['b']),signedpct(u['gain']),fmt(v['a']),fmt(v['b']),signedpct(v['gain'])])
    d.add('othertext'+side,('单卡'if ch==11 else'双卡')+'更换主干及请求内容后的相同工作量对照',
         '14 6 12 9 11 14 10 11','输入 / 输出|并发|主模型原版|优化后|增幅|较小模型原版|优化后|增幅',notes,
         f'x{n}lr x{n}lv x{n}sr x{n}sv · newticket · mathprefix · ceval · gsm · transfertext.py · checktext.sh')
def other11(d):transfertables(d,11)
def other13(d):transfertables(d,13)
