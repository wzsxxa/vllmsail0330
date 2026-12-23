#!/usr/bin/env bash
set -eu
python -u src/parallel13.py "$1" check --set check --seed 27 --reps 7
python -u src/parallel13.py "$1" hold --set check --seed 59 --reps 7
