#!/usr/bin/env bash
# regenerate EVERY MIMIC-IV allocation table with strict
# out-of-fold inputs -- LOS predictions (5-fold, whole cohort) and the mortality proxy
# (same 5 folds). Recipe = the July residual-A jobs (run_job_iv_phase1/1b + b321g53c2),
# see docs/REPRODUCE.md.
# Ordered by headline priority so a partial run still yields the most important tables.
set -u
cd "$(dirname "$0")/../.."
export PCR_RESULTS="${PCR_RESULTS:-$PWD/results}"
export PCR_DATA_ROOT="${PCR_DATA_ROOT:-$PWD/data}"
OUT="$PCR_RESULTS/trace/oof_job_iv_rawL1"
mkdir -p "$OUT"
OOF="$PCR_RESULTS/trace/oof"
export PCR_RESIDUAL_LOS=1 PCR_RESIDUAL_OPTION=A PCR_RESIDUAL_TDEC_H=24 PCR_RESIDUAL_FLOOR_H=2
export PCR_TRACE_PRED_LOS=$OOF/mimic4_rawL1_oof_los.csv PCR_TRACE_OOF_FOLDS=$OOF/mimic4_fold_assignment.csv
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
S=scripts

step () { local tag=$1; shift
  echo "### [$(date +%H:%M:%S)] BEGIN $tag" | tee -a "$OUT/driver.log"
  "$@" > "$OUT/${tag}.log" 2>&1
  echo "### [$(date +%H:%M:%S)] END   $tag rc=$?" | tee -a "$OUT/driver.log"
}

echo "===== JOB oof_iv_rawL1 START $(date) =====" | tee -a "$OUT/driver.log"
# 1) main bed-sweep (tab:main_bedsweep, fig:trace_bedsweep, crossdataset IV rows)
step bedsweep     python $S/run_trace_experiment.py --family second_shock_family \
                    --bed-sweep 0.40,0.45,0.50,0.55,0.60,0.65 --seeds 30 --hours 336 \
                    --max-stays 100000 --stress extreme --resample
# 2) formal validation at the headline point (tab:validation): 30 seeds x 5 schedules
VAL_BED=0.50 VAL_SEEDS=30 step validation python $S/run_validation.py
# 3) head-to-head baselines (tab:baselines, CS-2h for tab:timeliness)
step p2_baselines python $S/run_p2_table.py
# 4) component ablation (tab:ablation)
step ablation     python $S/run_trace_ablation.py --seeds 30
# 5) weight sensitivity + backlog (tab:sensitivity)
step sensitivity  python $S/run_p3_sensitivity.py
# 6) LOS value: pred vs oracle vs none (tab:losvalue)
LC_SEEDS=30 step losceiling python $S/run_losceiling.py
# 7) adaptive / dynamic priority (tab:adaptive)
step dynprio      python $S/run_dynprio.py
# 8) robustness (tab:robust)
step robustness   python $S/run_robustness.py
# 9) residual-LOS comparison (tab:residual_compare): A primary already in validation; backlog + B + confound
VAL_BED=0.50 VAL_SEEDS=30 step backlogA python $S/run_residual_backlog.py
PCR_RESIDUAL_OPTION=B VAL_BED=0.50 VAL_SEEDS=30 step validationB python $S/run_validation.py
PCR_RESIDUAL_OPTION=B VAL_BED=0.50 VAL_SEEDS=30 step backlogB python $S/run_residual_backlog.py
step confound     python $S/check_residual_confound.py --dataset mimiciv
# 10) frontier figure + subgroup fairness
step frontier     python $S/run_trace_frontier.py --seeds 30 --png "$OUT/frontier_bed05_oof.png"
step subgroup     python $S/run_p4_subgroup.py
echo "===== JOB oof_iv_rawL1 DONE  $(date) =====" | tee -a "$OUT/driver.log"
