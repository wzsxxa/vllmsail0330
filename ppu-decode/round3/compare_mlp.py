from mlp import layers,run
import os
from pathlib import Path
import torch

if __name__ == "__main__":
    torch.manual_seed(2026)
    torch.cuda.set_stream(torch.cuda.Stream())
    paths = layers(Path(os.environ["MODEL"]))
    base = (None,None)
    specs = [(("mv",1024,8,64),("mv",1024,8,256)),
             (("swiglu",1024,8,64),("mv",1024,8,256)),
             (("swiglu",1024,8,64),None), (("swiglu",1024,16,0),None)]
    run([base]*4 + [item for _ in range(4) for s in specs for item in (base,s,base)], paths)
