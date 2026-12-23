"""Leave one task ID out across all rounds, then recompute paired time ratios. Uses archive observations only."""
import csv,sys
sys.dont_write_bytecode=True
import audit

def omitted(prefix):
    source={c['id']:c for name in ('selection','transfer')for c in audit.get('desktop/'+name+'.json')['cases']}
    assert len(source)==91
    records=[]
    for rep in ['A','B']:
        a,b=[audit.visit(prefix+rep+'_'+tag,source)for tag in ['raw','joint']]
        assert a.keys()==b.keys()==source.keys()
        records.extend((a[key],b[key])for key in sorted(source))
    complete=[row for row in records if all(x['score']==1 for x in row)]
    keys=sorted({x['id']for x,y in complete})
    for key in keys:
        keep=[row for row in complete if row[0]['id']!=key]
        assert len(complete)-len(keep)in [1,2]
        before,after=(sum(x['total_s']+x['init_s']+x['judge_sec'] for x in same)for same in zip(*keep))
        yield [prefix,key,len(complete)-len(keep),len(keep),before,after,before/after-1]
def generate():
    writer=csv.writer(sys.stdout)
    writer.writerow(['执行组','剔除的任务编号','剔除的共同成功次数','保留的共同成功次数','原全程（s）','新全程（s）','速度增幅'])
    for tag in ['cross','flex','scope','check']:
        data=sorted(omitted(tag),key=lambda r:r[-1])
        for row in data:writer.writerow([*row[:4],*[format(v,'.8f')for v in row[4:6]],format(row[6],'.6%')])
        print(tag,len(data),format(data[0][-1],'.2%'),format(data[-1][-1],'.2%'),file=sys.stderr)
if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8-sig',newline='')
    generate()
