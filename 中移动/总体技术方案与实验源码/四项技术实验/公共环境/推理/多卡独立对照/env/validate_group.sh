#!/usr/bin/env bash
# Usage shown in validate13.sh. The client checks the registered plan first.
set -euo pipefail
cd "$(dirname "$0")/.."; export T="$PWD"
source env/lab.sh
tag=$1; cards=$2; nseq=$3; budget=$4; path=$5
workers=(); names=(); opt=()
if [[ $path != standard ]];then
  export MP13_ROWS="$path"; opt=(--worker-cls mpworker.Worker13)
else
  unset MP13_LIB MP13_ROWS MP13_CUT
fi
stopgroup(){ for t in "${names[@]}"; do if [[ -d raw/$t ]]; then touch "raw/$t/STOP";fi; done; for p in "${workers[@]}";do wait "$p"||true;done; }
trap stopgroup EXIT
IFS='/' read -ra groups <<< "$cards"
for i in "${!groups[@]}"; do
  c=${groups[$i]}; sub=$tag; if (( i>0 ));then sub="${tag}_$i";fi
  [[ ! -d raw/$sub ]] || exit 2
  n=$(tr -dc ',' <<< "$c"|wc -c); p=$((28300+${c%%,*}))
  bash env/start.sh "$sub" "$c" --nseq "$nseq" --budget "$budget" --port "$p" --cache "mp_${n}_${nseq}_${budget}_${c%%,*}" "${opt[@]}" &
  workers+=($!); names+=("$sub")
done
all=$(IFS=,;echo "${names[*]}")
python -u src/validation13.py "$all"
