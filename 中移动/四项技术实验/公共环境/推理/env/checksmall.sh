#!/usr/bin/env bash
set -eu
source env/lab.sh
pairtrial(){
  local name=$1 first=$2 second=$3 port1=$4 port2=$5
  local tag1=a$1 tag2=b$1
  local params='--mdl MIDDLE --mm --budget 8192 --nseq 4 --length 24576 --mem .88 --limit-mm-per-prompt {"image":6,"video":0}'
  python src/series.py "+$tag1 $first --port $port1 $params"
  python -c "import measure;measure.boot('$tag1')"
  python src/series.py "+$tag2 $second --port $port2 $params --worker-cls cworker.Fused --spec 2"
  python -c "import measure;measure.boot('$tag2')"
  echo begin "$name"
  bash app/desk.sh agent "$T/app/scopeedit.py" "$T/app/$name.json"
  ( source env/eval.sh;python app/fullscore.py "${name}_raw" "${name}_joint" >"logs/$name.score" 2>&1 )
  python app/audit.py "${name}_raw" "${name}_joint"
  python app/scopelog.py "${name}_raw" "${name}_joint"
  ( source env/eval.sh;python app/target_audit.py "${name}save" "${name}_raw" "${name}_joint" )
  echo "scored $name"
  python src/series.py "$tag1 stop" "$tag2 stop"
}
if [[ $1 = A ]];then pairtrial checkA 2 3 37601 37602;fi
pairtrial checkB 3 2 37603 37604
