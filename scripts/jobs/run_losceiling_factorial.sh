#!/usr/bin/env bash
# isolate LOS vs mortality-proxy contribution to the
# in-sample -> OOF throughput drop. bed=0.50 only, 30 seeds, thread-pinned, sequential.
set -u
cd "$(dirname "$0")/../.."
export PCR_RESULTS="${PCR_RESULTS:-$PWD/results}"
export PCR_DATA_ROOT="${PCR_DATA_ROOT:-$PWD/data}"
OUT="$PCR_RESULTS/trace/oof_job_iv_rawL1/losceiling_factorial"; mkdir -p "$OUT"
OOF=$PCR_RESULTS/trace/oof
export PCR_RESIDUAL_LOS=1 PCR_RESIDUAL_OPTION=A PCR_RESIDUAL_TDEC_H=24 PCR_RESIDUAL_FLOOR_H=2
export LC_SEEDS=30 LC_BED=0.50
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

# Cell A: OOF LOS + in-sample proxy
echo "### [$(date +%H:%M:%S)] BEGIN cellA_oofLOS_insampleProxy" >> "$OUT/driver.log"
export PCR_TRACE_PRED_LOS=$OOF/mimic4_rawL1_oof_los.csv
unset PCR_TRACE_OOF_FOLDS
python scripts/run_losceiling.py > "$OUT/cellA_oofLOS_insampleProxy.log" 2>&1
echo "### [$(date +%H:%M:%S)] END   cellA exit=$?" >> "$OUT/driver.log"

# Cell B: in-sample LOS + OOF proxy
echo "### [$(date +%H:%M:%S)] BEGIN cellB_insampleLOS_oofProxy" >> "$OUT/driver.log"
export PCR_TRACE_PRED_LOS=$PCR_RESULTS/trace/transformer_moe_los_mimiciv.csv
export PCR_TRACE_OOF_FOLDS=$OOF/mimic4_fold_assignment.csv
python scripts/run_losceiling.py > "$OUT/cellB_insampleLOS_oofProxy.log" 2>&1
echo "### [$(date +%H:%M:%S)] END   cellB exit=$?" >> "$OUT/driver.log"

echo "===== factorial DONE $(date) =====" >> "$OUT/driver.log"
