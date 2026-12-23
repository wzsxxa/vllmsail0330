"""Three independent blocks for one-card and TP2 endpoints. Rotate service startup order.
Keep lengths, decoding settings and client identical within each block.
"""
import sys,requests
import measure as m
from buffer import buffered
def test(tag,index):
    requests.Response.iter_lines=buffered
    m.boot(tag)
    cases=[(1,128,128),(1,512,128),(1,2048,64),(4,128,128),(8,128,128),(1,128,512)]
    cases=cases[index*2:]+cases[:index*2]
    m.speed('hold',[(b,s,n,'report')for b,s,n in cases],num=8,seed=[2181,4650,5383][index])
if __name__=='__main__':test(sys.argv[1],int(sys.argv[2]))
