"""Negative tests on private 48-byte fixtures. Distribution checkpoints never change."""
from pathlib import Path
import tempfile,struct,os,copy,time,json,sys
from checkpoint import scan,CheckError,assign
def fixture(dest,case):
    dest=Path(dest)
    rec={
        'model.layers.0.mlp.up_proj.weight':dict(shape=[2,4],dtype='BF16',data_offsets=[0,16]),
        'model.layers.1.mlp.up_proj.weight':dict(shape=[4,4],dtype='BF16',data_offsets=[16,48])
    }
    filename='model-00001-of-00001.safetensors'
    w={k:filename for k in rec};total=48;payload=bytes(total);depth=2;a,b=list(rec)
    if case=='bad_shard_name':w[a]='../outside.safetensors'
    if case=='absent_shard':w[b]='other.safetensors'
    if case=='index_entry':w.pop(a)
    if case=='type_shape':rec[a]['dtype']='NONE'
    if case=='gap':rec[b]['data_offsets'][0]+=2
    if case=='overlap':rec[b]['data_offsets'][0]-=2
    if case=='byte_length':rec[a]['shape'][1]=3
    if case=='truncated':payload=payload[:-2]
    if case=='tail':payload+=b'00'
    if case=='missing_tensor':w['model.norm.weight']=filename
    if case=='layers':depth=3
    if case=='total':total+=32
    buf=json.dumps(rec).encode()
    if case=='duplicate_key':buf=buf[:-1]+b','+buf[1:]
    header=struct.pack('<Q',len(buf)if case!='header_bound'else 10**9)
    data=header+buf+payload
    if case=='short_header':data=data[:4]
    (dest/filename).write_bytes(data)
    (dest/'config.json').write_text(json.dumps(dict(num_hidden_layers=depth)))
    (dest/'model.safetensors.index.json').write_text(json.dumps(dict(weight_map=w,metadata=dict(total_size=total))))
forcase='clean bad_shard_name absent_shard index_entry type_shape gap overlap byte_length truncated tail missing_tensor layers total duplicate_key header_bound short_header nondivisible'.split()
def main():
    out=[]
    for case in forcase:
        elapsed=[]
        for i in range(20):
            with tempfile.TemporaryDirectory()as dest:
                fixture(dest,case);start=time.perf_counter_ns();found='clean'
                try:
                    rec,_,tc=scan(dest)
                    assign(rec,4 if case=='nondivisible'else 2,1,tc['num_hidden_layers'])
                except CheckError as e:found=str(e)
                elapsed.append((time.perf_counter_ns()-start)/1000)
                assert found==('gap_or_overlap'if case in ('gap','overlap')else case),(case,found)
        out.append(dict(case=case,category=found,reps=len(elapsed),microseconds=elapsed))
    Path('raw/inventory/guard.json').write_text(json.dumps(out,indent=1))
    print(len(out),sum(x['reps']for x in out))
if __name__=='__main__':main()
