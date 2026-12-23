from finalrules import rules20
from crossmodel import crossmodel20,shared20
from replay20 import replay20
from scopetest import scope20
from trust20 import checked_actions,robust
from combine20 import supplement20,cross20
from stream20 import wire20,prefix20,branch20,balanced20,howbranch20
from pilot20 import pilot20
from trial20 import trial20
from tools20 import tools20,vision20,cold20
from lookup20 import session20,lang20,gate20
from queue20 import queue20,shares20
from pool20 import pool20
from first20 import *
def build():
    d=Ledger(20)
    for step in (opening20,wire20,balanced20,prefix20,branch20,howbranch20,pool20,session20,lang20,gate20,queue20,shares20,tools20,vision20,cold20,pilot20,trial20,supplement20,cross20,checked_actions,robust,replay20,scope20,crossmodel20,shared20,rules20):step(d)
    d.save()
if __name__=='__main__':build()
