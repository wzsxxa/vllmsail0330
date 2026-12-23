#!/usr/bin/env bash
set -eu
bash env/fgroup.sh 8 "$1" 4,5,6,7,8,9,10,11 check "$2" 7
