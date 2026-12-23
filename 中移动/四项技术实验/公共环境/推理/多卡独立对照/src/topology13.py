"""Enumerate a fixed card set before vLLM is launched. Use actual ICN adjacency and per-replica memory admission."""
from pathlib import Path
from itertools import combinations
from collections import Counter
import json,sys,re

def read_topology(text):
    entries={}
    for row in text.splitlines():
        cols=row.strip().split()
        if not cols or not re.fullmatch(r'PPU[0-9]+',cols[0]) or cols[1].startswith('PPU'):continue
        i=int(cols[0][3:]); vals=[]
        for v in cols[1:]:
            if v=='X' or v=='SYS' or v.startswith('ICN'):vals.append(v)
            else:break
        assert vals[i]=='X'
        entries[i]=vals
    n=len(entries);assert n>0 and sorted(entries)==list(range(n))
    out={(i,j):entries[i][j] for i in range(n) for j in range(n)}
    assert all(v==out[j,i] for (i,j),v in out.items())
    return out

def components(topo,cards):
    left=set(cards);groups=[]
    while left:
        root=min(left);s={root}
        while True:
            linked={j for j in left if any(topo[i,j].startswith('ICN') for i in s)}
            if not linked-s:break
            s.update(linked)
        left-=s;groups.append(sorted(s))
    return groups

def tally(topo,groups):
    links=Counter(topo[i,j] for g in groups for i,j in combinations(g,2))
    return {key:links[key]for key in ('ICN2','ICN1','SYS')}
def partitions(topo,cards):
    cards=sorted(cards);assert len(cards)==8 and len(set(cards))==8
    candidates=[]
    for z in combinations(cards[1:],3):
        a=[cards[0],*z]; b=sorted(set(cards)-set(a))
        c=tally(topo,[a,b])
        candidates.append({'groups':[a,b],**c})
    return sorted(candidates,key=lambda r:(r['SYS'],-r['ICN2'],r['groups']))
def plan(topo,cards,memory_ok,slots=32,budget=8192):
    # Conservative, offline rule restricted to the tested 8-card topology.
    cc=components(topo,cards);candidates=partitions(topo,cards);best=candidates[0]
    split=(len(cc)==2 and all(len(q)==4 for q in cc) and best['SYS']==0 and
           memory_ok and slots%2==budget%2==0)
    groups=best['groups'] if split else [sorted(cards)]
    return dict(cards=sorted(cards),links=tally(topo,[cards]),components=cc,
                tp4_fits=memory_ok,groups=groups,slots=slots//len(groups),budget=budget//len(groups),
                candidates=candidates)
if __name__=='__main__':
    topo=read_topology(Path('raw/topology.txt').read_text())
    for kind,dev in [('connected',range(8,16)),('separated',range(4,12))]:
        d=plan(topo,list(dev),True)
        Path('raw',kind+'.json').write_text(json.dumps(d,indent=1)+'\n')
        print(kind,d['links'],d['components'],d['groups'],Counter(c['SYS']for c in d['candidates']))
