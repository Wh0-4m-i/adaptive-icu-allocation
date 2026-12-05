# Evidence logs

Aggregate outputs (means, CIs, tests) of the runs behind the paper's tables. They contain **no patient-level rows**.

| Folder | Produced by | Content |
|---|---|---|
| `mimic4_allocation/` | `scripts/jobs/run_job_oof_iv_rawL1.sh`, `run_losceiling_*.sh`, `run_job_extras.sh` | MIMIC-IV replay logs (bed sweep, validation, baselines, ablation, sensitivity, LOS ceiling, robustness, residual-LOS, confound, frontier, subgroup) |
| `mimic3_allocation/` | `scripts/jobs/run_job_oof_mimic3_rawL1.sh` | MIMIC-III replay logs |
| `los_oof_metrics/` | `scripts/kfold_oof_los_rawL1.py` | Per-fold MAE / MedAE / R2 of the Transformer-MoE (5 stay-level folds) |
| `los_baselines/` | `benchmarks/` | Per-baseline fold metrics for the LOS comparison table |
| `review_checks/` | `run_task2_paired_subgroup.py`, `run_validation.py` | Paired subgroup tests, headline validation, backlog significance |

Headline cross-check (`mimic4_allocation/validation.log`, bed scale 0.50, 30 seeds x 5 schedules):
PCR-COCO vs PCR-First-COCO CS-4h difference +3.32 pp (paired permutation p = 5e-5); throughput equivalent
within the 5% TOST margin; critical backlog 161.4 h (`backlogA.log`). LOS MAE/MedAE on MIMIC-IV
2.110 / 0.816 d (`los_oof_metrics/mimic4_rawL1_kfold_metrics.csv`).

Additional logs: `mimic4_allocation/arrival_stress.log` (uniform vs empirical arrivals), `calibration.log` (mortality proxy, full cohort),
`los_rank.log` (Spearman and long-stay underestimation), `los_baselines/bench3/` (classical regression baselines).
