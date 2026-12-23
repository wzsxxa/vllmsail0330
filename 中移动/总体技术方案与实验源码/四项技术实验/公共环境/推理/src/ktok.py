"""Build text-only native tokenizer resources. No model repository Python is imported."""
from pathlib import Path
import tiktoken,tiktoken.load,os,sys,hashlib,json,ast,requests
from transformers.convert_slow_tokenizer import TikTokenConverter
src=Path('models/k16');dest=Path('models/k16text');dest.mkdir(exist_ok=True)
p=Path('models/pattern_k.txt')
if not p.is_file():
    r=requests.get('https://www.modelscope.cn/models/moonshotai/Kimi-VL-A3B-Instruct/resolve/master/tokenization_moonshot.py',timeout=45)
    r.raise_for_status();p.write_bytes(r.content)
check=hashlib.sha256(p.read_bytes()).hexdigest()
assert check=='0ae85e29c37689fefe41b8bfdb7aebd9a0152defedbf37fae0f8413000512029'
node=next(x for x in ast.walk(ast.parse(p.read_text()))if isinstance(x,ast.Assign)and getattr(x.targets[0],'id',None)=='pat_str')
pattern='|'.join(ast.literal_eval(node.value.args[0]))
j=json.loads((src/'tokenizer_config.json').read_text())
n=json.loads((src/'config.json').read_text())['text_config']['vocab_size']
table=tiktoken.load.load_tiktoken_bpe(str(src/'tiktoken.model'))
sp={i:j['added_tokens_decoder'].get(str(i),{}).get('content',f'<|reserved_token_{i}|>') for i in range(len(table),n)}
ref=tiktoken.Encoding(name='local',pat_str=pattern,mergeable_ranks=table,special_tokens={v:i for i,v in sp.items()})
print(len(table),n,len(sp),flush=True)
tok=TikTokenConverter(vocab_file=str(src/'tiktoken.model'),pattern=pattern,extra_special_tokens=list(sp.values())).converted()
for i,v in sp.items():assert tok.token_to_id(v)==i,(i,v,tok.token_to_id(v))
texts=[q['question']for q in json.load(open(os.environ['CE']))]+[json.loads(s)['question']for s in Path(os.environ['GSM']).read_text().splitlines()]
texts+=list(sp.values())+['<|im_system|>system<|im_middle|>You are a helpful assistant<|im_end|><|im_user|>user<|im_middle|>中文材料321456abcABC<|im_end|><|im_assistant|>assistant<|im_middle|>']
ok=0
for text in texts:
    a=tok.encode(text,add_special_tokens=False).ids
    b=ref.encode(text,allowed_special='all')
    if a==b and tok.decode(a,skip_special_tokens=False)==text:ok+=1
    elif ok<5:print(a[:50],b[:50])
print('met',ok,'of',len(texts))
assert ok==len(texts)
tok.save(str(dest/'tokenizer.json'))
for f in src.iterdir():
    if f.is_file()and f.name not in ('tiktoken.model','tokenizer_config.json','tokenizer.json'):
        if not (dest/f.name).exists():(dest/f.name).symlink_to(f.resolve())
j.pop('auto_map',None);j['tokenizer_class']='PreTrainedTokenizerFast'
(dest/'tokenizer_config.json').write_text(json.dumps(j,indent=2))
Path('raw/inventory/ktoken.json').write_text(json.dumps(dict(n=len(texts),same=ok,base=len(table),extra=len(sp),vocab=n,pattern_src_sha256=check,tokenizer_sha256=hashlib.sha256((dest/'tokenizer.json').read_bytes()).hexdigest())))
