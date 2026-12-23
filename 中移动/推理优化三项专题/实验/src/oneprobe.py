"""Three distinct lengths, no concurrent calls, no references to answers."""
import measure as m,json,sys
m.boot(sys.argv[1])
with (m.dest/'requests.jsonl').open('x',buffering=1)as f:
    for length in (128,512,2048,3270):
        a=m.req(m.prom(('trace_row',length),length),96)
        print(json.dumps(a),file=f)
        print(length,len(set(a['ids'])),flush=True)
