"""Check all questions after fresh deployments of distinct text backends."""
from data import *
def architectures():
    return [('主模型','s_ref','s_ref'),('稠密结构','gg9','denseFull'),('稀疏结构','ds15','sparseFull'),('视觉文本侧','kk2','textFull')]
def archfull(d):
    cells=[]
    for lab,s,t in architectures():
        assert tag(s)['checkpoint']==tag(t)['checkpoint']
        c,g=[score(t,q)for q in ('ceval','gsm')]
        for ds,size in [('ceval',128),('gsm',64)]:
            x=sorted(rows(s,ds),key=lambda v:v['i'])[:size]
            y=answers(t,ds)[:size]
            assert [(q['i'],q['q'],q['gold'])for q in x]==[(q['i'],q['q'],q['gold'])for q in y]
            print('subset retained',lab,ds,sumf(x,'hit'),sumf(y,'hit'),sum(xx['a']==yy['a']for xx,yy in zip(x,y)))
        cells.append([lab,c['hit'],pct(c['rate']),g['hit'],pct(g['rate']),g['limit'],g['invalid']])
        print(lab,'CE invalid',c['invalid'],'GSM length and invalid',sum(v['stop']=='length'and v['pred']is None for v in answers(t,'gsm')))
    d.add('whole11','四种文本服务在两套完整题集上的判定与回答长度限制','15 11 12 11 12 10 10','结构|选择正确|选择得分率|数学正确|数学得分率|达上限|未提取',cells,'s_ref denseFull sparseFull textFull · ceval gsm · env/archfull.sh · src/quality.py')
def audits():
    return [('稠密结构','denseFull','fmtDense'),('稀疏结构','sparseFull','fmtSparse'),('视觉文本侧','textFull','fmtText')]
classlabels={'exact':'严格符合','marked':'少量标记','box':'单一方框数值','bare':'独立数值','tail':'末行仍有其他内容','earlier':'标记见于上文','other':'其他含数字文本','absent':'无数字'}
def reextract(a,b):
    assert tag(a)['checkpoint']==tag(b)['checkpoint']
    x,y=answers(a,'gsm'),answers(b,'gsm')
    for before,after in zip(x,y,strict=True):
        assert (before['i'],before['q'],before['a'],before['gold'])==(after['i'],after['q'],after['old_a'],after['gold'])
        assert after['same']==(after['a']==before['a'])
        if after['same']:
            assert after['pred']==before['pred']and before['stop']==after['stop']
        assert (after['mode']=='exact')==(after['pred']is not None)
        for label,yes in [('last','last_hit'),('restore','restored_hit')]:
            assert (after[label]is not None and Decimal(after[label])==Decimal(after['gold']))==after[yes]
    return list(zip(x,y))
def metrics11(d):
    values=[]
    for lab,a,b in audits():
        pairs=reextract(a,b)
        v=fields(pairs,1)
        gap=[x for x in v if x['pred']is None]
        restored=[x for x in gap if x['restore']is not None]
        loose=[x for x in gap if x['last']is not None]
        values.append([lab,sumf(v,'same'),len(gap),sum(x['stop']=='length'for x in gap),len(restored),sumf(restored,'restored_hit'),len(loose),sumf(loose,'last_hit')])
        print(lab,collections.Counter(fields(v,'mode')),len(restored),sumf(restored,'restored_hit'),'loose wrong',len(loose)-sumf(loose,'last_hit'),
               'still identical',sum(x['same'] for x in gap),'first loose wrong',[(q['i'],q['gold'],q['last'],q['mode']) for q in loose if not q['last_hit']][:3])
    d.add('markers11','按原提示重新答题后检查末行格式与数值提取','15 11 11 10 10 10 10 10','结构|全文相同|未提取|达上限|仅读末行|相符|全文末数|相符',
          values,'denseFull sparseFull textFull fmtDense fmtSparse fmtText · gsm · src/residue.py · env/tailstudy.sh')
