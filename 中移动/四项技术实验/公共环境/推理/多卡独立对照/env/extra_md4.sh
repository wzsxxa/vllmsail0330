set -eu
python -u src/native13.py "$1" native 4 6 222 live
python -u src/native13.py "$1" cold 4 4 222 cold
