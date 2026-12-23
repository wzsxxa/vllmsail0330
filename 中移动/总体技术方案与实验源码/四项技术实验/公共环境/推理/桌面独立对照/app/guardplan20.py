"""Three-arm comparison. Keep the prior policy and a separate original sequential control."""
import sys
from plan20 import register
LIMITED=(('raw',1,1440,'reference'),('focus',6,640,'grammar'),('safe',6,640,'grammar'))
SEED4=814307
if __name__=='__main__':register(sys.argv[1],int(sys.argv[2]),LIMITED,SEED4,'guarded20.py')
