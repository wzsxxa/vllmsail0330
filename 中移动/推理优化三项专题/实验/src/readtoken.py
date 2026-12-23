"""Save a small reproduction table for the observed responses only. No full vocabulary required for offline checking."""
import json,hashlib
from pathlib import Path
from tokenizers import Tokenizer

def check():
    tokenizer=Path('models/main235/tokenizer.json')
    tok=Tokenizer.from_file(str(tokenizer))
    results=[]
    for path in ('meter6orig/meter','meter6lean/meter','guard6lean/format'):
        with Path('raw',path+'.jsonl').open()as f:
            results.extend(x for line in f for x in json.loads(line)['rows'])
    assert len(results)==384
    used=sorted(set(i for x in results for i in x['ids']))
    vocab={i:tok.decode([i],skip_special_tokens=True)for i in used}
    for x in results:
        assert tok.decode(x['ids'],skip_special_tokens=True)==x['answer']==''.join(vocab[i]for i in x['ids'])
    assert not any('\ufffd'in s for s in vocab.values())
    data=dict(checkpoint='main235',tokenizer_sha256=hashlib.sha256(tokenizer.read_bytes()).hexdigest(),
              outputs=len(results),tokens=sum(x['n']for x in results),entries=vocab)
    path=Path('raw/inventory/readtoken.json')
    with path.open('x')as f:json.dump(data,f,ensure_ascii=False,indent=2);f.write('\n')
    print(path, data['outputs'],data['tokens'],len(vocab))

if __name__=='__main__':check()
