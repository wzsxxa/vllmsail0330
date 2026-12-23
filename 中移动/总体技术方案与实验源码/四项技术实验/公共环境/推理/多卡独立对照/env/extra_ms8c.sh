set -eu
python -u src/continuous13.py "$1" 59
python -u src/boundary13.py "$1"
