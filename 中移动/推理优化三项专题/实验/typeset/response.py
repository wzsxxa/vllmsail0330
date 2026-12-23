from data import *
def buffered_pairs(base,new,x,y):
    assert tag(x)['cards']==tag(y)['cards']
    for u,v in [(base,x),(new,y)]:
        def standard(t):
            c=config(t)[:];del c[c.index('--port')+1]
            return c
        assert standard(u)==standard(v),(u,v,config(u),config(v))
    a=[]
    for k in ('regular','rep_b','rep_c'):
        p=pair(x,y,k)
        ref,opt=(base,new) if k=='regular'else {'s_ref':('sr2b','sj2b'),'t_b45':('tb67b','tj67b'),'q_ref':('qb8b','qj8b'),'oct4':('ob4b','oj4b')}[base]
        for title,t in [(ref,x),(opt,y)]:pair(title,t,k)
        a.append(p)
    return a
def response11(d):
    v=buffered_pairs('s_ref','s_join2','front6','frontj6')
    def listrow(t,x):
        a=flat(fields(t,'rep'))
        return [x,fmt(t[0]['a']),fmt(t[0]['b']),pct(t[0]['gain']),pct(min(fields(t,'gain'))),pct(min(a)),sum(z>=.2 for z in a)]
    d.add('front11','改为按块读取响应后单卡六种负载的独立复测','8 11 11 10 11 11 10','输入组|单路原值|单路新值|单路增幅|最低分组|最低单批|达标批数',
          [listrow(t,x) for x,t in zip('ABC',v)],'front6 frontj6 · regular rep_b rep_c · buffer.py · measure.py')
    print('front11',[(min(u['rep']),u['key']) for u in flat(v)if min(u['rep'])<.2])
def response13(d):
    cells=[]
    for i,(s,t,x,y)in enumerate([('t_b45','t_join45','front67','frontj67'),('q_ref','q_join8','front8r','frontj8'),('oct4','octm4','frontoct','frontjoct')]):
        v=buffered_pairs(s,t,x,y)
        low=min(flat(v),key=lambda z:z['gain'])
        pairs=flat(fields(flat(v),'rep'))
        print(x,low['kind'],low['key'],[(min(u['rep']),u['key'])for u in flat(v)if min(u['rep'])<.2])
        cells.append([2<<i,*[pct(k['gain']) for k in [v[0][0],v[0][3],v[0][4]]],pct(low['gain']),pct(min(pairs)),sum(z['gain']>=.2 for z in flat(v)),sum(z>=.2 for z in pairs)])
    d.add('front13','服务配置不变时按块读取流式响应的独立复测','8 11 11 11 11 11 9 9','卡数|单路|四路|八路|最低分组|最低批次|通过组|通过批',cells,
          'front67 frontj67 front8r frontj8 frontoct frontjoct · regular rep_b rep_c · buffer.py')
