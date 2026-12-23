"""Independent, rotated service order, fresh tasks and transfer from the long-input boundary."""
from data import *
conditions=[(1,128,128),(1,512,128),(1,2048,64),(4,128,128),(8,128,128),(1,128,512)]
def holdpanel(n):
    base={s:{k:[]for k in (2,3)}for s in conditions}
    original,second={1:('s_ref','sr2b'),2:('t_b45','tb67b'),4:('q_ref','qb8b'),8:('oct4','ob4b')}[n]
    known={v['q'] for tag0,ds in [(original,'regular'),(second,'rep_b'),(second,'rep_c')]for r in selected(tag0,ds)for v in r['rows']}
    assert len(known)==3*5*16
    checks=set()
    for i in range(3):
        names=[f'h{n}b{i}m{k}'for k in [0,2,3]]
        expected=names[i:]+names[:i]if n==1 else names[-i:]+names[:-i]
        assert sorted(names,key=lambda t:tag(t)['ts'])==expected
        assert all(tag(older)['end_ts']<tag(later)['ts']for older,later in zip(expected,expected[1:]))
        assert len(tag(names[0])['cards'])==n
        assert all(tag(t)['cards']==tag(names[0])['cards']==tag(f'h{n}b0m0')['cards'] and tag(t)['checkpoint']==tag(original)['checkpoint']for t in names)
        for t in names:assert delta(selected(t,'hold'),'prefix_cache_hits_total')==0
        for v in selected(names[0],'hold'):
            keys=[z['q']for z in v['rows']]
            assert len(set(keys))==len(keys) and not set(keys).intersection(known|checks)
            checks.update(keys)
        for k,other in zip((2,3),names[1:]):
            pairs=pair(names[0],other,'hold')
            assert [p['key'][:3]for p in pairs]==conditions[i*2:]+conditions[:i*2]
            for p in pairs:base[p['key'][:3]][k].append(p)
    assert len(checks)==3*8*16
    return base
def hold(d,c):
    n=1 if c==11 else 2
    dataset=holdpanel(n)
    panel=[]
    for shape,x in dataset.items():
        branches=[x[k]for k in (2,3)]
        b,s,y=shape
        cell=[b,f'{s} / {y}']
        for branch in branches:
            a=fields(branch,'gain');w=flat(fields(branch,'rep'))
            assert len(a)==3 and len(w)==24
            cell.extend([pct(min(a)),pct(max(a)),sum(u>=.2 for u in w)])
        panel.append(cell)
    tags=' '.join(f'h{n}b{i}m{k}'for i in range(3)for k in (0,2,3))
    d.add('hold'+str(c),('单卡'if n==1 else'双卡')+'轮换启动顺序后各组吞吐增幅及达标批数','7 15 11 11 8 11 11 8','并发|输入 / 输出|两步最低|两步最高|批数|三步最低|三步最高|批数',panel,
          tags+' · hold · src/hold.py · env/hold.sh')
    for k in (2,3):
        a=flat([x[k]for x in dataset.values()]);w=flat(fields(a,'rep'))
        print('hold',n,k,sum(t['gain']>=.2 for t in a),min(fields(a,'gain')),sum(u>=.2 for u in w),min(w))
    qa,qb=f'hb{n}q',f'h{n}b2m3'
    assert tag(qa)['cards']==tag(qb)['cards']
    for ds in ('ceval','gsm'):
        print(qa,qb,ds,shift(qa,qb,ds))
def hold11(d):
    hold(d,11)
    refreshcost(d,11,[1])
    stepquality(d,11,[1])

def hold13(d,places=(2,4,8)):
    hold(d,13)
    refreshcost(d,13,places)
    stepquality(d,13,places)
    panel=[]
    ids=[]
    for n in places:
        data=holdpanel(n)
        for k in (2,3):
            q=flat([x[k]for x in data.values()])
            v=fields(q,'gain');w=flat(fields(q,'rep'))
            least=q[v.index(min(v))]['key']
            assert len(v)==18 and len(w)==144
            panel.append([n,k,pct(min(v)),f'{least[0]} 路 {least[1]} / {least[2]}',sum(a>=.2 for a in v),pct(min(w)),sum(a>=.2 for a in w)])
        qa,qb=f'hb{n}q',f'h{n}b2m3'
        assert tag(qa)['cards']==tag(qb)['cards']
        for ds in ('ceval','gsm'):
            print(qa,qb,ds,shift(qa,qb,ds))
        for i in range(3):
            ids.append(tuple(v['q'] for r in selected(f'h{n}b{i}m0','hold')for v in r['rows']))
    assert len(set(ids))==3
    d.add('repeatwide13','原版与两种预测步数在相同工单下的逐组和逐批比较','8 8 13 20 12 13 12',
        '卡数|步数|最低分组|对应负载|达标组数|最低单批|达标批数',panel,
        'h{2,4,8}b{0,1,2}m{0,2,3} · hold · env/hold.sh · src/hold.py')
def refreshcost(d,ch,places):
    entries=[];names=[]
    for n in places:
        tags=lambda k:[f'h{n}b{i}m{k}'for i in range(3)]
        for shape in (conditions if ch==11 else [conditions[0],conditions[4]]):
            x,y,r=shape
            row=([x,f'{y} / {r}'] if ch==11 else [n,x])
            parts=[]
            for k in (2,3):
                names.extend(tags(k))
                sel=flat([[u for u in selected(t,'hold')if (u['b'],u['s'],u['n'])==shape]for t in tags(k)])
                assert len(sel)==24
                v=flat(fields(sel,'rows'))
                assert len(v)==24*x
                intervals=[]
                for request in v:
                    q=request['t']
                    assert len(q)==request['events'] and all(pos[0]>0 for pos in q)
                    assert q[0][1]==request['ttft']
                    intervals+= [v[1]-u[1]for u,v in zip(q,q[1:])]
                parts.append([fmt(mf(v,'ttft')),fmt(mf(v,'events'),1),fmt(q95(intervals))])
                print(n,shape,k,'capacity',[runner(t)['size']for t in tags(k)],'TTFT count p95',parts[-1])
            row+=flat(zip(*parts))
            entries.append(row)
    d.add('refresh'+str(ch),('单卡各类负载'if ch==11 else '输入和输出各 128 个 token')+'采用两步与三步预测时的响应间隔',
          '8 14 11 11 10 10 11 11'if ch==11 else'8 8 11 11 10 10 11 11',
          ('并发|输入 / 输出|'if ch==11 else'卡数|并发|')+'两步首响|三步首响|两步次数|三步次数|两步间隔|三步间隔',
          entries,' '.join(dict.fromkeys(names))+' · hold · rows.t · service.log · src/buffer.py')
def stepquality(d,ch,places):
    names=[];a=[]
    for n in places:
        left,right=f'hb{n}q',f'h{n}b2m3'
        names.extend([left,right])
        assert tag(left)['checkpoint']==tag(right)['checkpoint']and tag(left)['cards']==tag(right)['cards']
        for ds,title in [('ceval','C-Eval'),('gsm','GSM8K')]:
            r=shift(left,right,ds)
            assert r['b']-r['a']==r['fixed']-r['lost']
            a.append([n,title,*[int(r[x])for x in ('a','b','lost','fixed','equal_pred','same')]])
    d.add('stepquality'+str(ch),'在相同卡组上重新部署原版与三步预测后的逐题核对','8 14 11 11 10 10 11 11','卡数|题集|原答对|新答对|对转错|错转对|答案相同|全文相同',a,' '.join(names)+' · ceval · gsm · src/quality.py')
