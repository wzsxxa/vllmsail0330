"""Start replicas one by one, replacing a failed, isolated launch before any task is dispatched."""
from pathlib import Path
from scaling import *
import requests
def paired(label,port):
    tags=[]
    try:
        for j,start in enumerate([4,6,8,10]):
            for attempt in range(1,4):
                tag=label+str(start)+'a'+str(attempt)
                if (Path('raw')/tag).exists():raise FileExistsError(tag)
                x=subprocess.Popen([sys.executable,'src/host.py',tag,str(start)+','+str(start+1),'--port',str(port+j*4+attempt),'--worker-cls','layoutworker.Layout'])
                p=Path('raw')/tag/'runner.json'
                tags.append(tag)
                for _ in range(420):
                    if x.poll()!=None:break
                    if p.exists()and 'ready'in ctl(tag):break
                    time.sleep(1)
                if p.exists() and 'ready'in ctl(tag)and x.poll()is None:
                    print('confirmed ready',tag,flush=True)
                    break
                if p.exists():stop(tag)
                tags.pop()
                print('isolated retry',tag,flush=True)
                time.sleep(12)
            else:raise RuntimeError(start)
        for t in tags:m.boot(t)
        bench(label,tags,['steady','mixed'])
    finally:
        for t in tags:
            if (Path('raw')/t/'runner.json').exists():stop(t)
if __name__=='__main__':paired(sys.argv[1],int(sys.argv[2]))
