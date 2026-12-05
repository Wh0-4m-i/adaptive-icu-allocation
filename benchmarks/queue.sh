#!/bin/bash
# usage: queue.sh <dataset> <bench...>   -- runs baselines sequentially on the shared 5 folds
ds=$1; shift
cd "$(dirname "$0")"
for b in "$@"; do
  echo "$(date +%H:%M:%S) START bench $b $ds" >> queue_$ds.status
  python3 run_oof_baseline.py --bench $b --dataset $ds > log_b${b}_${ds}.txt 2>&1
  echo "$(date +%H:%M:%S) END   bench $b $ds exit=$?" >> queue_$ds.status
done
