"""Compare TP ownership and whole-stage estimates to the sizes of the actual BF16 tensors."""
from pathlib import Path
import sys,json,hashlib,struct,collections,os,math
defs=Path('raw/inventory')
model=Path('models/main235')
def compile_plan():
    shapes=json.loads((model/'config.json').read_text())
    b=json.loads((model/'model.safetensors.index.json').read_text())['weight_map']
    assert len(b)==36945 and len(set(b.values()))==118
    p=8;kv=shapes['num_key_value_heads']
    assert p%kv==0 and not shapes['tie_word_embeddings']
    use=collections.defaultdict(lambda:[0,0,0])
    depths=collections.Counter();seen=set();attn=shapes['head_dim']
    sections=['uniform','kv','router','norm']
    for path in sorted(set(b.values())):
        with (model/path).open('rb')as f:
            n=int.from_bytes(f.read(8),'little')
            m=json.loads(f.read(n));m.pop('__metadata__',None)
        for name,meta in m.items():
            assert name not in seen and b[name]==path and meta['dtype']=='BF16'
            seen.add(name)
            a,c=meta['data_offsets'];size=c-a
            dims=meta['shape']
            assert math.prod(dims)*2==size
            if name.endswith(('.k_proj.weight','.v_proj.weight')):
                assert dims==[attn*kv,shapes['hidden_size']]
                cat,units='kv',kv
            elif name.endswith('.mlp.gate.weight'):
                assert dims==[shapes['num_experts'],shapes['hidden_size']]
                cat,units='router',1
            elif name.endswith('norm.weight'):
                assert dims in ([attn],[shapes['hidden_size']]),(name,dims)
                cat,units='norm',1
            else:
                assert size%p==0
                cat,units='uniform',p
            use[cat][0]+=1;use[cat][1]+=size;use[cat][2]+=size//units
            if name.startswith('model.layers.'):
                depths[int(name.split('.')[2])]+=size
    assert seen==set(b)
    assert sum(u[1]for u in use.values())==json.loads((defs/'dense235.json').read_text())['bytes']
    assert list(sorted(depths.values()))==sorted(json.loads((defs/'ppplan.json').read_text())['cases'][0]['layers'])
    runner=Path(os.environ['VLIB'])/'model_executor'
    hashes={}
    for path,checks in [('models/qwen3_moe.py',['self.embed_tokens = VocabParallelEmbedding(','self.lm_head = ParallelLMHead(','self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)','self.gate = GateLinear(']),('layers/fused_moe/router/gate_linear.py',['class GateLinear(ReplicatedLinear)'])]:
        raw=(runner/path).read_bytes()
        assert all(q.encode()in raw for q in checks)
        hashes[path]=hashlib.sha256(raw).hexdigest()
    info=dict(cfg={k:shapes[k]for k in ['hidden_size','head_dim','num_key_value_heads','num_hidden_layers','num_attention_heads','num_experts','num_experts_per_tok','vocab_size']},code=hashes,tp=p,
          memory={k:dict(tensors=n,total=x,each=y,redundant=y-x//p)for k,(n,x,y)in use.items()})
    (defs/'share235.json').write_text(json.dumps(info,indent=1)+'\n')
    print(info['memory'])
    print('estimated GiB',sum(u[2]for u in use.values())/2**30)
if __name__=='__main__':compile_plan()
