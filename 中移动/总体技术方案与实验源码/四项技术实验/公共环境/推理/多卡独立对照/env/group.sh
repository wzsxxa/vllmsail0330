#!/usr/bin/env bash
# Usage: bash env/group.sh referenceA 4,5,6,7 32 8192 grid 1 5 standard [quality]
set -euo pipefail
cd "$(dirname "$0")/.."; export T="$PWD"
source env/lab.sh
tag=$1; cards=$2; nseq=$3; budget=$4; suite=$5; seed=$6; reps=$7; path=$8; quality=${9:-none}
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
python -u src/parallel13.py "$all" "$suite" --set "$suite" --seed "$seed" --reps "$reps"
if [[ "$quality" == both ]];then
  if (( ${#names[@]} == 1 ));then python -u src/quality.py "$tag" both 0 16;else python -u src/qpool.py "$all" 16;fi
fi
if [[ -e "env/extra_${tag}.sh" ]];then bash "env/extra_${tag}.sh" "$all";fi
