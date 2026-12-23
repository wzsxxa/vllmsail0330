"""Local vLLM service launcher. One output directory per independent start."""
from pathlib import Path
import os,json,hashlib,time,subprocess,sys,socket,signal,urllib.request
from argparse import ArgumentParser
def main():
    p=ArgumentParser()
    p.add_argument('tag');p.add_argument('cards')
    p.add_argument('--mdl',default='HYBRID')
    p.add_argument('--dp',type=int,default=1)
    p.add_argument('--pp',type=int,default=1)
    p.add_argument('--nseq',type=int,default=16)
    p.add_argument('--length',type=int,default=8192)
    p.add_argument('--budget',type=int,default=4096)
    p.add_argument('--mem',type=float,default=.84)
    p.add_argument('--port',type=int)
    p.add_argument('--no-prefix',action='store_true')
    p.add_argument('--cache')
    p.add_argument('--extra',nargs='*',default=[])
    args,extra=p.parse_known_args()
    path=Path('raw')/args.tag
    assert args.tag.replace('_','').isalnum()
    cards=[int(x)for x in args.cards.split(',')]
    assert len(set(cards))==len(cards) and len(cards)%args.pp==0
    port=args.port or 27200+cards[0]
    with socket.socket()as s:
        s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        s.bind(('127.0.0.1',port));s.listen(1)
    path.mkdir(parents=True,exist_ok=False)
    model=os.environ.get(args.mdl,args.mdl)
    env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=args.cards,VLLM_CACHE_ROOT=str(Path('cache',args.cache or args.tag).resolve()),PROJ3_DATA=str(path.resolve()))
    cmd=['vllm','serve',model,'--host','127.0.0.1','--port',str(port),'--served-model-name','lab','--max-num-seqs',str(args.nseq),'--max-model-len',str(args.length),'--max-num-batched-tokens',str(args.budget),'--gpu-memory-utilization',str(args.mem),'--dtype','bfloat16','--tensor-parallel-size',str(len(cards)//args.pp),'--pipeline-parallel-size',str(args.pp),'--attention-backend','FLASH_ATTN','--no-enable-prefix-caching' if args.no_prefix else '--enable-prefix-caching']
    if args.mdl in ['HYBRID','SMALL','MIDDLE']:cmd+=['--language-model-only']
    if args.dp>1:
        assert len(cards)%(args.pp*args.dp)==0
        cmd[cmd.index('--tensor-parallel-size')+1]=str(len(cards)//(args.pp*args.dp))
        cmd+=['--data-parallel-size',str(args.dp),'--data-parallel-size-local',str(args.dp)]
    assert not any('speculative' in v or 'quantization' in v for v in extra)
    cmd+=extra
    meta=dict(tag=args.tag,cards=cards,port=port,argv=sys.argv[1:],cmd=cmd,checkpoint={f:hashlib.sha256((Path(model)/f).read_bytes()).hexdigest()for f in ['config.json','model.safetensors.index.json','tokenizer.json']if (Path(model)/f).is_file()},env={k:env[k]for k in ['CUDA_VISIBLE_DEVICES','VLLM_USE_AOT_COMPILE','VLLM_CACHE_ROOT','OMP_NUM_THREADS','NCCL_P2P_DISABLE','NCCL_ALGO','PCCL_ALGO','VLLM_DISABLE_CUSTOM_ALL_REDUCE','TQ_MODE','WQ','FASTKV','RHT','TQ','CAL_TABLE','ADAPT','MP13_ROWS','MP13_LIB','MP13_CUT','PROJ3_OPT','PROJ3_FUSE','BLOCK_TAU','BLOCK_VARIANT','BLOCK_TEMP','VLLM_PP_LAYER_PARTITION']if k in env})
    def save():
        tmp=path/'runner.tmp';tmp.write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n');tmp.replace(path/'runner.json')
    start=time.perf_counter();meta['ts']=time.time()
    with open(path/'service.log','w')as log:
        proc=subprocess.Popen(cmd,stdout=log,stderr=log,env=env,start_new_session=True)
        meta.update(pid=proc.pid,runner=os.getpid());save()
        print(args.tag,[proc.pid,port],flush=True)
        def stop(*_):
            if proc.poll()is None:os.kill(proc.pid,signal.SIGTERM)
        signal.signal(signal.SIGTERM,stop)
        try:
            while proc.poll()is None:
                if (path/'STOP').exists():
                    stop()
                    try:proc.wait(timeout=65)
                    except subprocess.TimeoutExpired:
                        if proc.poll()is None:os.killpg(proc.pid,signal.SIGTERM)
                    break
                if 'ready' not in meta:
                    try:
                        with urllib.request.urlopen('http://127.0.0.1:%d/health'%port,timeout=1)as r:
                            if r.status==200:
                                meta['ready']=time.perf_counter()-start;save()
                                print('ready',args.tag,round(meta['ready'],2),flush=True)
                    except (OSError,TimeoutError):pass
                time.sleep(.25 if 'ready'not in meta else 1.)
        except BaseException:
            stop();raise
        finally:
            meta['rc']=proc.wait();meta['end_ts']=time.time();save()
            print('end',args.tag,meta['rc'],flush=True)
    if 'ready'not in meta:sys.exit(2)
if __name__=='__main__':main()
