"""Reconcile unused embedding padding after exact token-to-ID checks."""
import os,hashlib,json,shutil
from pathlib import Path
from safetensors.torch import save_file,load_file
from safetensors import safe_open
from tokenizers import Tokenizer
import torch
a=Path(os.environ['DENSE']);b=Path(os.environ['DRAFT']);p=Path('models/draft_aligned')
p.mkdir(exist_ok=True)
v,w=[Tokenizer.from_file(str(x/'tokenizer.json')).get_vocab()for x in (a,b)]
assert v==w
d=json.loads((a/'config.json').read_text());e=json.loads((b/'config.json').read_text())
na=d['vocab_size'];nb=e['vocab_size']
assert max(v.values())<nb<=na and e['tie_word_embeddings']
fn='model.safetensors'
u=load_file(str(b/fn))
key='model.embed_tokens.weight'
assert key in u and 'lm_head.weight'not in u and u[key].shape[0]==nb
# Pad with a duplicate of token 0; in a tie greedy argmax always chooses the smaller ID.
old=u[key]
u[key]=torch.cat([old,old[:1].expand(na-nb,-1)],0)
for f in b.glob('*'):
    if f.is_file() and f.name not in (fn,'config.json'):shutil.copyfile(f,p/f.name)
e['vocab_size']=na
(p/'config.json').write_text(json.dumps(e,indent=2))
save_file(u,str(p/fn),metadata={'format':'pt'})
with safe_open(p/fn,framework='pt')as z:
    assert all(torch.equal(u[k],z.get_tensor(k))for k in u)
m=dict(target=na,draft=nb,nominal=len(v),max_id=max(v.values()),extra=na-nb,tensors=len(u),tied=True,shape=list(old.shape))
print(m);Path('raw/inventory/draft.json').write_text(json.dumps(m,indent=2))
