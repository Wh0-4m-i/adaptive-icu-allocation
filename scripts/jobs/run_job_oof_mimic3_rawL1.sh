#!/usr/bin/env bash
# MIMIC-III cross-dataset replication with strict out-of-fold
# LOS + mortality proxy. Mirrors run_job_mimic3_residual.sh (A bedsweep at III's contention
# regime -> tab:crossdataset; B robustness; confound), see docs/REPRODUCE.md.
set -u
cd "$(dirname "$0")/../.."
export PCR_RESULTS="${PCR_RESULTS:-$PWD/results}"
export PCR_DATA_ROOT="${PCR_DATA_ROOT:-$PWD/data}"
OUT="$PCR_RESULTS/trace/oof_job_mimic3_rawL1"
mkdir -p "$OUT"
OOF="$PCR_RESULTS/trace/oof"
export PCR_RESIDUAL_LOS=1 PCR_RESIDUAL_TDEC_H=24 PCR_RESIDUAL_FLOOR_H=2
export PCR_TRACE_PRED_LOS=$OOF/mimic3_rawL1_oof_los.csv PCR_TRACE_OOF_FOLDS=$OOF/mimic3_fold_assignment.csv
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
S=scripts
step () { local tag=$1; shift
  echo "### [$(date +%H:%M:%S)] BEGIN $tag" | tee -a "$OUT/driver.log"
  "$@" > "$OUT/${tag}.log" 2>&1
  echo "### [$(date +%H:%M:%S)] END   $tag rc=$?" | tee -a "$OUT/driver.log"
}
echo "===== JOB oof_mimic3_rawL1 START $(date) =====" | tee -a "$OUT/driver.log"
PCR_RESIDUAL_OPTION=A step A_bedsweep python $S/run_trace_mimic3.py --beds 0.40,0.45,0.50 --seeds 30
PCR_RESIDUAL_OPTION=B step B_bedsweep python $S/run_trace_mimic3.py --beds 0.45 --seeds 30
PCR_RESIDUAL_OPTION=A step AB_confound python $S/check_residual_confound.py --dataset mimiciii
echo "===== JOB oof_mimic3_rawL1 DONE  $(date) =====" | tee -a "$OUT/driver.log"
