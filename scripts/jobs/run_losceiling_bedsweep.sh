#!/usr/bin/env bash
# losceiling across the full bed-scale sweep,
# with Variant B (raw-L1) OOF LOS as scoring input. CPU-only (ProcessPoolExecutor),
# does not touch the GPU. Reports every bed scale regardless of outcome.
# NOTE: thread-pinned after an earlier run without pinning oversubscribed the
# 32-core box (24 pool workers x unbounded BLAS threads -> load avg ~490, silent
# incomplete run at bed=0.40 with 0 results despite exit=0).
set -u
cd "$(dirname "$0")/../.."
export PCR_RESULTS="${PCR_RESULTS:-$PWD/results}"
export PCR_DATA_ROOT="${PCR_DATA_ROOT:-$PWD/data}"
OUT="$PCR_RESULTS/trace/oof_job_iv_rawL1/losceiling_bedsweep"; mkdir -p "$OUT"
OOF=$PCR_RESULTS/trace/oof
export PCR_RESIDUAL_LOS=1 PCR_RESIDUAL_OPTION=A PCR_RESIDUAL_TDEC_H=24 PCR_RESIDUAL_FLOOR_H=2
export PCR_TRACE_PRED_LOS=$OOF/mimic4_rawL1_oof_los.csv PCR_TRACE_OOF_FOLDS=$OOF/mimic4_fold_assignment.csv
export LC_SEEDS=30
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for bed in 0.40 0.45 0.50 0.55 0.60 0.65; do
  echo "### [$(date +%H:%M:%S)] BEGIN bed=$bed" >> "$OUT/driver.log"
  LC_BED=$bed python scripts/run_losceiling.py > "$OUT/bed_${bed}.log" 2>&1
  echo "### [$(date +%H:%M:%S)] END   bed=$bed exit=$?" >> "$OUT/driver.log"
done
echo "===== losceiling bed-sweep DONE $(date) =====" >> "$OUT/driver.log"

# Chained (not concurrent, to avoid the oversubscription above): the ORIGINAL
# in-sample LOS + in-sample proxy comparison at bed=0.50.
OUT2="$PCR_RESULTS/trace/oof_job_iv_rawL1/losceiling_original_insample"; mkdir -p "$OUT2"
export PCR_TRACE_PRED_LOS=$PCR_RESULTS/trace/transformer_moe_los_mimiciv.csv
unset PCR_TRACE_OOF_FOLDS
export LC_BED=0.50
echo "### [$(date +%H:%M:%S)] BEGIN original-in-sample bed=0.50" >> "$OUT2/driver.log"
python scripts/run_losceiling.py > "$OUT2/bed_0.50.log" 2>&1
echo "### [$(date +%H:%M:%S)] END   original-in-sample exit=$?" >> "$OUT2/driver.log"
