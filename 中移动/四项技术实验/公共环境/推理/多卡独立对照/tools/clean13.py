"""Independent rebuild: check source digests and mixed-shape tests. No timing data."""
from paired13 import *
def verify_recompile():
    folder=ROOT/'独立编译'
    if not folder.exists():return None
    x=j(folder/'check_sources.json')
    for name,sha in x['sources'].items():
        assert name in {'src/direct.cu','src/staged.cu','src/verify13.py','src/peer13.py','env/large.sh','env/compile.sh','env/micro.sh'}
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==sha
    assert len(x['sources'])==7
    trials=[]
    for name,tp in [('256',8),('512',4)]:
        library='libmore'+name+'.so';m=x['libraries']
        assert m[library]['previous']==j(D/'changes13'/('optimized'+str(tp)+'_r0.json'))['sha256']
        for i in range(2):
            y=j(folder/'changes13'/f'check{name}_2_r{i}.json')
            assert y['sha256']==m[library]['rebuilt']and y['secondary']==m['libdirect.so']['rebuilt']
            assert y['cut']==2 and y['library']==library and y['rank']==i and y['devices']=='12,13'
            assert len(y['sizes'])==48 and min(y['sizes'])==1 and max(y['sizes'])==32 and y['width']==5120
            assert len(y['trials'])==24 and all(d['mismatches']==[0]*48 for d in y['trials'])
            assert y['elements']==sum(y['sizes'])*24*5120
            trials.append(dict(threads=int(name),rank=i,positions=y['elements'],errors=0))
    return dict(checked_sources=len(x['sources']),outputs=trials)
if __name__=='__main__':print(verify_recompile())
