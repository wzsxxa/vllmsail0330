set -eu
python -u src/native13.py "$1" native 8 6 903 live
python -u src/native13.py "$1" cold 8 4 903 cold
