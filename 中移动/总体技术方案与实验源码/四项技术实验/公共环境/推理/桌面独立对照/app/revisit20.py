"""Four-way crossover. Registration precedes any model or task launch."""
import sys
from plan20 import register
RETRY=(('raw',1,1440,'reference'),('ui',6,960,'grammar'),('joint',6,960,'grammar'),('focus',6,640,'grammar'))
SEED2=987653
if __name__=='__main__':register(sys.argv[1],int(sys.argv[2]),RETRY,SEED2,'repair20.py')
