from pathlib import Path
import os,sys,json,time,math,random,hashlib
import torch
import torch.nn.functional as F
from block import Block

def fetch():
    pieces=[torch.load(f'models/latent/set{k:04}.pt',map_location='cpu',weights_only=True)for k in range(0,1024,16)]
    data={k:torch.cat([z[k]for z in pieces]).to('cuda')for k in pieces[0]}
    return data

def setup(data):
    groups=[((data['pos'][:,0]>=a)&(data['pos'][:,0]<b)).nonzero().flatten()for a,b in [(0,768),(768,896),(896,1024)]]
    counts=data['truth'][groups[0]].cpu().flatten().bincount(minlength=152064)
    v=torch.argsort(counts,descending=True,stable=True)[:3071]
    v=v[counts[v]>0]
    vocab=torch.cat([torch.tensor([-1]),v])
    mapping=torch.zeros(152064,dtype=torch.int64);mapping[v]=torch.arange(1,len(v)+1)
    data['x']=mapping.cuda()[data['prev']];data['y']=mapping.cuda()[data['truth']]
    return groups,vocab,mapping

def evaluate(data,ix,net,weight=1.,temp=1.,details=False):
    sums=[];dims=[];q=[];ts=[];loss=[]
    with torch.inference_mode(),torch.autocast(device_type='cuda',dtype=torch.bfloat16):
        for idx in ix.split(1024):
            h,x,y=(data[k][idx]for k in ('hidden','x','y'))
            preds,prob=net.greedy(h,x,weight,temp)
            if weight==1.0 and temp==1.0:
                z=net.teacher(h,x,y);loss.append(F.cross_entropy(z.flatten(0,1),y.flatten(0,1),reduction='none'))
            dims.append(preds==y)
            q.append(prob)
            ts.append(y!=0)
    correct=torch.cat(dims).cpu();guard=correct.long().cumprod(1);prob=torch.cat(q).cpu();seen=torch.cat(ts).cpu()
    stats=dict(count=len(guard),reach=guard.sum(0).tolist(),ind=correct.sum(0).tolist(),known=seen.sum(0).tolist(),accept=float(guard.float().sum(1).mean()),ce=float(torch.cat(loss).mean()) if loss else None)
    if details:return stats,guard,prob
    return stats

def fit(variant,epochs):
    torch.manual_seed(777);torch.cuda.manual_seed_all(777);random.seed(777)
    start=time.perf_counter()
    data=fetch()
    (train,dev,test),vocab,mapping=setup(data)
    cfg=dict(variant=variant,v=len(vocab))
    net=Block(**cfg).cuda();net.train()
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.012,foreach=False)
    batch=1024;steps=epochs*math.ceil(len(train)/batch)
    root=Path('raw/train');path=Path('models/block_'+variant+'.pt')
    count=0;best=-1.;bestepoch=0;bestloss=100.
    with (root/(variant+'.jsonl')).open('w',buffering=1)as log:
        def emit(**v):
            v.update(sec=time.perf_counter()-start)
            print(json.dumps(v),file=log);print(v,flush=True)
        emit(cfg=cfg,seed=777,ntrain=len(train),ndev=len(dev),ntest=len(test),batch=batch,params=sum(p.numel()for p in net.parameters()),n_vocab=len(vocab),p0=float((data['y'][train]==0).float().mean()),allsteps=steps)
        for ep in range(epochs):
            net.train()
            vals=[]
            for idx in train[torch.randperm(len(train),device='cuda')].split(batch):
                count+=1
                lr=.0017*min(1,count/100)*(.15+.85*(1+math.cos(count/steps*math.pi))/2)
                opt.param_groups[0]['lr']=lr;opt.zero_grad(set_to_none=True)
                h,x,y=(data[k][idx]for k in ('hidden','x','y'))
                with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
                    score=net.teacher(h,x,y)
                    loss=F.cross_entropy(score.flatten(0,1),y.flatten(0,1))
                loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step();vals.append(loss.detach())
                if count in (1,10,100):print('iter',count,loss.item(),time.perf_counter()-start,flush=True)
            net.eval()
            val=evaluate(data,dev,net)
            if val['accept']>best:
                best=val['accept'];bestepoch=ep+1;bestloss=val['ce']
                torch.save(dict(cfg=cfg,params={k:v.cpu()for k,v in net.state_dict().items()},mapping=mapping,vocab=vocab,epoch=bestepoch),path)
            emit(epoch=ep+1,train_ce=float(torch.stack(vals).mean()),lr=lr,peak=torch.cuda.max_memory_allocated(),**val)
        saved=torch.load(path,map_location='cpu',weights_only=True)
        net.load_state_dict(saved['params']);net.eval()
        emit(test=evaluate(data,test,net),dev_best=best,dev_loss=bestloss,bestepoch=bestepoch,hash=hashlib.sha256(path.read_bytes()).hexdigest())
        for g,ids in [('dev',dev),('test',test)]:
            for w in ([0.,.5,1.,1.5]if variant=='markov'else[1.]):
                summary,acc,prob=evaluate(data,ids,net,weight=w,details=True)
                curve=[];perf=prob.cumprod(1)
                for tau in [0.,.05,.1,.2,.3,.4,.5,.65,.8,.95]:
                    use=perf>=tau
                    curve.append(dict(tau=tau,issued=use.sum(0).tolist(),accepted=(acc*use).sum(0).tolist(),empty=int((~use[:,0]).sum())))
                emit(dataset=g,weight=w,curve=curve,**summary)
                if w==1.:
                    tasks=data['pos'][ids,0].cpu()
                    bytask=[]
                    for i in tasks.unique():
                        d=tasks==i
                        bytask.append(dict(i=int(i),n=int(d.sum()),category=int(i%8),reach=acc[d].sum(0).tolist(),conf=prob[d].mean(0).tolist()))
                    with (root/f'{variant}_{g}.jsonl').open('w')as f:
                        for row in bytask:print(json.dumps(row),file=f)
if __name__=='__main__':fit(sys.argv[1],int(sys.argv[2])if len(sys.argv)>2 else 14)
