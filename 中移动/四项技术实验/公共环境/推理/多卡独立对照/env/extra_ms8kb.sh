set -eu
python -u src/continuous13.py "$1" 27
python -u src/quality.py "$1" both 0 16
