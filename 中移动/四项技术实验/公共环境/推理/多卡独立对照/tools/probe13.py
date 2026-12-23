from paired13 import *
@lru_cache(None)
def verify(name):
    world=int(name[-1]); tags=sorted((D/'changes13').glob(name+'_r*.json'))
    assert len(tags)==world
    rows=[j(p)for p in tags]
    assert [z['rank']for z in rows]==list(range(world))
    for z in rows:
        assert z['sizes']==rows[0]['sizes'] and z['width']==5120 and z['devices']==rows[0]['devices']
        assert len(z['devices'].split(','))==world and z['sha256']==rows[0]['sha256']
        assert len(z['sizes'])==48 and min(z['sizes'])==1 and max(z['sizes'])==(j(D/f"final{world}.json")["rows"] if name.startswith("optimized")else 32)
        assert len(z['trials'])==24 and z['elements']==sum(z['sizes'])*24*5120
        assert all(v['step']==i and v['mode']==('replay'if i%3 else'eager') and v['mismatches']==[0]*48 for i,v in enumerate(z['trials']))
    if name.startswith('tuned') and world>2:
        from tune13 import tune
        plan=tune(world)
        assert plan==j(D/f'tuned{world}.json')
        assert all(z['cut']==plan['cut'] and z['library']=='lib'+plan['algorithm']+'.so'for z in rows)
        if plan['cut']:assert all(z['secondary']==verify('direct'+str(world))['hash'] for z in rows)
    if name.startswith(('optimized','moved')):
        from refine13 import refine
        plan=refine(world)
        assert plan==j(D/f'final{world}.json')
        assert all(z['cut']==plan['cut'] and z['library']=='lib'+plan['algorithm']+'.so'for z in rows)
        if plan['cut']:assert all(z['secondary']==verify('direct'+str(world))['hash'] for z in rows)
    return dict(world=world,devices=z['devices'],hash=z['sha256'],input_n=48*24,output=sum(u['elements'] for u in rows),name=z['library'])
if __name__=='__main__':
    for name in sys.argv[1:]:print(name,verify(name))
