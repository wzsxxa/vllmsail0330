"""Fixed device budget switchback. All servers use native execution; the worker records only load-time metadata."""
from pathlib import Path
from series import ctl,stop
from router import bench
import sys,subprocess,time,measure as m,os
def trial(tp,port,label,serial=False):
    tags=[]
    try:
        for start in range(4,12,tp):
            tag=label+str(start);assert not (Path('raw')/tag).exists()
            x=subprocess.Popen([sys.executable,'src/host.py',tag,','.join(str(c) for c in range(start,start+tp)),'--port',str(port+start),'--worker-cls','layoutworker.Layout'])
            tags.append(tag)
            for _ in range(300):
                if x.poll()is not None:raise RuntimeError(tag)
                if (Path('raw')/tag/'runner.json').exists():break
                time.sleep(.2)
            if serial:m.boot(tag)
        for t in tags:m.boot(t)
        bench(label,tags,['steady','mixed'])
    finally:
        for tag in tags:
            if (Path('raw')/tag/'runner.json').exists():stop(tag)
if __name__=='__main__':
    for degree in sys.argv[1:]or [8,4,2]:
        tp=int(degree);trial(tp,30500+tp*20,'nat'+str(tp)+'x')
