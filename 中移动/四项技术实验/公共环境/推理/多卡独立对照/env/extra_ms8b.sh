set -eu
python -u src/continuous13.py "$1" 27
python -u src/quality.py "$1" both 0 16
python -u src/native13.py "$1" one 8 6 903 one
