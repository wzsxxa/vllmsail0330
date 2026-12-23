"""A fixed, public 262-byte K/V record linking the examples on pp. 43 and 49.
The default mode checks a PPU capture using only the Python standard library.
"""
import argparse,bisect,json,math,os,struct
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
P=128
SLOT=262
HEADS=4
SPAN=P*SLOT*HEADS
TABLE=[3,5]
POSITION=129
HEAD=2
FILL=0xD9

def need(flag,msg):
    if not flag:raise ValueError(msg)
def bf16(x):
    n=struct.unpack('<I',struct.pack('<f',x))[0]
    n=(n+32767+((n>>16)&1))&0xffff0000
    return struct.unpack('<f',struct.pack('<I',n))[0]
def fp32(x):return struct.unpack('<f',struct.pack('<f',x))[0]
def fwht(x):
    v=list(x)
    for t in range(8):
        p=1<<t
        for b in range(0,256,2*p):
            for j in range(b,b+p):
                a,c=v[j],v[j+p];v[j]=a+c;v[j+p]=a-c
    return [z/16 for z in v]
def inputs(sign,h):
    # A known target in the rotated frame, transformed back before BF16 rounding.
    a,b=.054,-.010
    c=math.sqrt((1-a*a-b*b)/254)
    rotated=[a,b]+[c*(1 if (j*17+j*j+3*h)%7<3 else -1)for j in range(254)]
    k=[bf16(t*s*(1+h/4))for t,s in zip(fwht(rotated),sign)]
    v=[((7*j+h+1)%16-8)*.125 for j in range(256)]
    return k,v
def combine(q):
    return bytes(i|(j<<4)for i,j in zip(q[::2],q[1::2]))
def expected(sign,h,c):
    k,v=inputs(sign,h)
    length=math.sqrt(sum(t*t for t in k))
    r=fwht([x*y/(length+1e-8)for x,y in zip(k,sign)])
    cut=[fp32((i+j)/2)for i,j in zip(c,c[1:])]
    keys=[bisect.bisect_right(cut,z)for z in r]
    lo=min(v);step=max(1e-8,(max(v)-lo)/15)
    vals=[max(0,min(15,int((x-lo)/step+.5)))for x in v]
    record=combine(keys)+struct.pack('<e',length)+combine(vals)+struct.pack('<ee',step,lo)
    need(len(record)==262,'record size')
    return record,r
def offset(stride,h):
    page=TABLE[POSITION//P]
    return page*stride+(POSITION%P)*HEADS*SLOT+h*SLOT

def capture(path):
    import torch
    from writekv import write
    from kv_eval import had,book
    torch.cuda.set_stream(torch.cuda.Stream())
    sign=(had(seed=1222)[:,0]*16).contiguous()
    signs=[int(v)for v in sign.cpu().tolist()]
    cent=book()
    cut=(cent[1:]+cent[:-1])/2
    k,v=zip(*(inputs(signs,h)for h in range(4)))
    ks=torch.tensor([k,v],dtype=torch.bfloat16,device='cuda')
    vs=torch.tensor([v,k],dtype=torch.bfloat16,device='cuda')
    slot=TABLE[POSITION//P]*P+(POSITION%P)
    idx=torch.tensor([slot,-1],device='cuda',dtype=torch.int32)
    results=[]
    for gap in [0,512]:
        stride=SPAN+gap
        buf=torch.full((7*stride,),FILL,dtype=torch.uint8,device='cuda')
        cache=buf.as_strided((7,P,4,262),(stride,1048,262,1))
        write(ks,vs,cache,idx,sign,cut)
        blob=buf.cpu().numpy().tobytes()
        start=offset(stride,0);end=start+1048
        guard=blob[:start]+blob[end:]
        need(guard==bytes([FILL])*len(guard),'outside selected slot')
        results.append(dict(step=stride,address=offset(stride,HEAD),body=blob[start:end].hex(),guards=len(guard),fill=FILL))
    rec=dict(page_table=TABLE,position=POSITION,head=HEAD,seed=1222,sign=signs,physical_slot=slot,
             dtype='bfloat16',records=results)
    with path.open('x') as out:json.dump(rec,out,indent=1)
def check(folder,path=None):
    data=json.loads((path or folder/'trace262.json').read_text(encoding='utf-8'))
    need((data['page_table'],data['position'],data['head'],data['seed'],data['physical_slot'])==(TABLE,POSITION,HEAD,1222,641),'fixture')
    sign=data['sign']
    need(len(sign)==256 and set(sign)=={-1,1},'sign')
    cent=json.loads((folder/'codebook.json').read_text(encoding='utf-8'))
    need(len(cent)==16 and sorted(cent)==cent,'codebook')
    heads=[expected(sign,h,cent)for h in range(4)]
    actual=b''.join(x for x,r in heads)
    items=data['records']
    need(len(items)==2 and [x['address']for x in items]==[672292,674852],'address validation')
    for z,gap in zip(items,[0,512]):
        step=SPAN+gap
        need(z['step']==step and z['address']==offset(step,HEAD),'page stride')
        need(z['guards']==step*7-1048 and z['fill']==FILL,'guards')
        observed=bytes.fromhex(z['body'])
        need(actual==observed,'CPU reference does not match hardware')
    t,r=heads[HEAD]
    need(t[0]==0x7B and t[130]==0xA3,'nibble order')
    norm=struct.unpack_from('<e',t,128)[0];step,minimum=struct.unpack_from('<ee',t,258)
    return dict(position=POSITION,slot=641,head=HEAD,offsets=[x['address']for x in items],bytes_verified=2*len(actual),
                key_input=r[:2],key_byte=hex(t[0]),value_byte=hex(t[130]),norm=norm,value_step=step,value_minimum=minimum)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--device',action='store_true',help='capture with the installed Triton kernel')
    ap.add_argument('--output',type=Path)
    args=ap.parse_args()
    src=ROOT/'results'
    out=args.output or src/'trace262.json'
    if args.device:
        os.environ.setdefault('Z',str(ROOT/'runtime'))
        capture(out)
    print(json.dumps(check(src,out),indent=2))
if __name__=='__main__':main()
