"""Reproduce the six end-to-end cases reading chunks of up to 8192 bytes, same request IDs and sampling as the original contrast."""
import requests,sys,measure as m
old=requests.Response.iter_lines
def buffered(self,chunk_size=512,**kw):
    return old(self,chunk_size=8192,**kw)
if __name__=='__main__':
    requests.Response.iter_lines=buffered
    m.boot(sys.argv[1])
    cases=[(1,128,128),(1,512,128),(1,2048,64),(4,128,128),(8,128,128),(1,128,512)]
    for seed,name in [(0,'regular'),(31,'rep_b'),(72,'rep_c')][:int(sys.argv[2])]:
        m.speed(name,[(b,s,n,'report')for b,s,n in cases],seed=seed)
