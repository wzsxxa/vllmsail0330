#!/usr/bin/env bash
set -euo pipefail
source env/lab.sh
dev=$1
run_replay(){
    local tag=$1 action=$2 port=$3
    python src/series.py "+$tag $dev --port $port --length 16384 --nseq 8 $action --kv-cache-memory-bytes 2147483648 --no-async-scheduling --scheduler-cls tracesched.TraceScheduler"
    local rc=0
    python src/series.py "$tag replaypool" || rc=$?
    python src/series.py "$tag stop"
    return "$rc"
}
run_replay seqbig --probe 26914
run_replay seqcompact --kv4 26915
