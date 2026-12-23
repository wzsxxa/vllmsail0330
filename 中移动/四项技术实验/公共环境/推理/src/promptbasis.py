"""Re-encode the synthetic inspection prompts for an offline check of their original measurement hashes.
No model weights or serving process required. Fails on a different template, tokenization or source list.
"""
from tokenizers import Tokenizer
from pathlib import Path
import gzip,json,hashlib
import range235
import measure as m

def inverse_byte_alphabet():
    # ByteLevel preserves this printable portion of Latin-1 and maps other byte values above U+00FF.
    visible=list(range(33,127))+list(range(161,173))+list(range(174,256))
    unseen=[i for i in range(256)if i not in visible]
    return {chr(i):i for i in visible}|{chr(256+j):i for j,i in enumerate(unseen)}

def reproduce():
    p=Path('models/main235/tokenizer.json')
    m.tok=Tokenizer.from_file(str(p))
    head,tail=map(m.encode,['<|im_start|>user\n','<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'])
    m.wrap=lambda:(head,tail)
    inputs=[range235.inputs(f)for f in (range235.OLD,range235.fresh)]
    index={}
    alphabet=inverse_byte_alphabet()
    values={}
    for j,series in enumerate(inputs):
        for (i,k),(tokens,prompt,positions,gold) in series.items():
            assert tokens==head+m.encode(prompt)+tail
            plain=tokens[len(head):-len(tail)]
            for t in set(plain):
                if t not in values:
                    piece=m.tok.id_to_token(t)
                    values[t]=bytes(alphabet[c]for c in piece).hex()
            assert b''.join(bytes.fromhex(values[t])for t in plain).decode()==prompt
            assert m.tok.decode(plain,skip_special_tokens=False)==prompt
            code=m.sha(tokens)
            assert code not in index
            index[code]=[j,i,k,plain]
    assert len(index)==96
    old={r['q']for ln in Path('raw/meter6lean/meter.jsonl').read_text().splitlines()for r in json.loads(ln)['rows']}
    assert old=={k for k,v in index.items()if v[0]==0}
    data=dict(header=head,tail=tail,byte_pieces=values,by_digest=index,tokenizer_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    content=gzip.compress(json.dumps(data,separators=(',',':'),sort_keys=True).encode(),compresslevel=7,mtime=0)
    target=Path('raw/inventory/readingprompts.json.gz')
    if target.exists():
        assert gzip.decompress(target.read_bytes())==gzip.decompress(content)
    else:
        with target.open('xb')as f:f.write(content)
    print('sequences',len(index),'size',len(content),'pieces',len(values))
if __name__=='__main__':reproduce()
