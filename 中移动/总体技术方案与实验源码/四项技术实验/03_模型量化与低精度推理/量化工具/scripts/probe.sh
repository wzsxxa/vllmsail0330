#!/usr/bin/env bash
set -eu
export PROBE=1
RUN=probe0 bash scripts/run.sh
RUN=probe4 TQ=turboquant_4bit_nc RHT=1222 bash scripts/run.sh
RUN=probep PROTECT=padded TQ=turboquant_4bit_nc RHT=1222 bash scripts/run.sh
