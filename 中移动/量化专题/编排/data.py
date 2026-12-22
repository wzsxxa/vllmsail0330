from report import *
wt=rows('weight.jsonl');kv=rows('kv.jsonl');mc=rows('micro.jsonl');sq=rows('smooth.jsonl');pg=rows('paged.jsonl');sw=rows('sweep.jsonl')
def select(a,**conds):
    return [t for t in a if all(t[k]==v for k,v in conds.items())]
def W(b=4,g=64,kind=None,alpha=0,clip=1):
    return [r for r in wt if r['b']==b and (r['k'] if g=='row' else g)==r['g'] and (kind is None or r['kind']==kind) and r['clip']==clip and r['alpha']==alpha]
def K(tr='rht',mode='all',fit=False):
    return [r for r in kv if (r['id']<4)==fit and r['tr']==tr and r['mode']==mode]
knames=['self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','mlp.gate_proj','mlp.up_proj','mlp.down_proj']
kn=['查询投影¹','键投影','值投影','门控投影','上投影','下投影']
kn[0]='查询投影'
layers=list(range(3,64,4))
def micro(n=34816,k=5120,b=8,g=None,m=1):
    if g is None:g=k if b==8 else 64
    return {r['mode']:r['us'] for r in select(mc,n=n,k=k,bits=b,g=g,m=m)}
def S(tr,mode,col='orel',fit=False):return mean(K(tr,mode,fit),col)
def qpos(tr,mode,key='orel',fit=False):
    return [mean(select(K(tr,mode,fit),layer=i),key) for i in layers]
def reportspeed(tag):
    return group([r for r in rows(tag+'/speed.jsonl') if r['repeat']>=0],['b','s','n'])
cases=[(1,128,128),(1,512,128),(1,2048,64),(4,128,128),(8,128,128),(1,128,512)]
def met(tag,cas=0,k='tps'):
    a=reportspeed(tag)[cases[cas]]
    assert len(a)==5
    if k in ('tps','sec'):return med(r[k] for r in a)
    return med(y[k] for r in a for y in r['rows'])
def gain(tag,cas=0,base='ref10'):
    return met(tag,cas)/met(base,cas)-1
def compare(t,b,path):
    a=rows(t+'/'+path+'.jsonl');z=rows(b+'/'+path+'.jsonl')
    assert len(a)==len(z) and len(a) in (1346,1319)
    assert all(x['gold']==y['gold'] and x['prompt']==y['prompt'] for x,y in zip(a,z))
    pos=sum(x['hit'] and not y['hit'] for x,y in zip(a,z))
    neg=sum(y['hit'] and not x['hit'] for x,y in zip(a,z))
    bc=sum(x['hit'] for x in z)
    return dict(n=len(a),base=bc,score=bc+pos-neg,pos=pos,neg=neg,loss=(neg-pos)/bc,delta=(pos-neg)/len(a))
