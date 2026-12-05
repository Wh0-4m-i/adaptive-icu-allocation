#!/usr/bin/env bash
# Supplementary MIMIC-IV / MIMIC-III replays: unseen schedules, stationary-heavy ablation,
# full-LOS occupancy convention, MIMIC-III bed scale 0.55, timeliness probe (CS-2h / phases).
# Run after run_job_oof_iv_rawL1.sh and run_job_oof_mimic3_rawL1.sh.
set -u
cd "$(dirname "$0")/../.."
export PCR_RESULTS="${PCR_RESULTS:-$PWD/results}"
export PCR_DATA_ROOT="${PCR_DATA_ROOT:-$PWD/data}"
OUT="$PCR_RESULTS/trace/oof_job_iv_rawL1/b7_extra"; mkdir -p "$OUT"
OOF="$PCR_RESULTS/trace/oof"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
S=scripts
step () { local tag=$1; shift
  echo "### [$(date +%H:%M:%S)] BEGIN $tag" >> "$OUT/driver.log"
  "$@" > "$OUT/${tag}.log" 2>&1; local rc=$?
  echo "### [$(date +%H:%M:%S)] END   $tag exit=$rc" >> "$OUT/driver.log"
}
export PCR_TRACE_PRED_LOS=$OOF/mimic4_rawL1_oof_los.csv PCR_TRACE_OOF_FOLDS=$OOF/mimic4_fold_assignment.csv
export PCR_RESIDUAL_LOS=1 PCR_RESIDUAL_OPTION=A PCR_RESIDUAL_TDEC_H=24 PCR_RESIDUAL_FLOOR_H=2
step unseen_schedules python $S/run_p5_unseen.py
step stationary_heavy python $S/run_trace_ablation.py --family "" --stress high --bed-scale 0.45 --seeds 30
step timeliness       python $S/run_timeliness_probe_residual.py
step arrival_stress   python $S/run_arrival_stress.py
step los_rank         python $S/check_los_rank.py
(export PCR_RESIDUAL_OPTION=B; step calibration python $S/run_p4_calibration.py)   # full 60,371-stay cohort
PCR_TRACE_PRED_LOS=$OOF/mimic3_rawL1_oof_los.csv PCR_TRACE_OOF_FOLDS=$OOF/mimic3_fold_assignment.csv \
  step mimic3_bed055 python $S/run_trace_mimic3.py --beds 0.55 --seeds 30
# full-LOS occupancy convention (residual-LOS switched off)
( unset PCR_RESIDUAL_LOS PCR_RESIDUAL_OPTION PCR_RESIDUAL_TDEC_H PCR_RESIDUAL_FLOOR_H
  export VAL_BED=0.50 VAL_SEEDS=30
  step fullLOS_validation python $S/run_validation.py
  step fullLOS_backlog    python $S/run_residual_backlog.py )
echo "===== extras DONE $(date) =====" >> "$OUT/driver.log"
