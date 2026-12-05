# Paper-to-code map

Paper: *Acuity-Aware Congestion-Sensitive ICU Bed Allocation and Prioritization via Adaptive Policy-Mixing Control* (IEEE Access).
All commands run from the repository root; see [REPRODUCE.md](REPRODUCE.md) for setup.
"Log" is the aggregate output shipped in `evidence/`.

| Paper item | What it reports | Script / job step | Log in `evidence/` |
|---|---|---|---|
| Method, Sections IV-V (acuity-aware cost, policy mixing, matching) | the controller | `pcr_coco_icu/scoring.py`, `bandit.py`, `optimization.py`, `simulator.py` | - |
| LOS model, Appendix (CSDI + Transformer-MoE) | imputer / predictor | `los_pipeline/src/models/csdi.py`, `transformer_moe.py`, `run_pipeline.py` | - |
| Table `los_all` (LOS error, 5 folds) | Transformer-MoE row | `scripts/kfold_oof_los_rawL1.py` | `los_oof_metrics/*_rawL1_kfold_metrics.csv` |
| Table `los_all` baselines | 6 reference groups x 3 datasets | `benchmarks/run_oof_baseline.py --bench {1,2,3,5_3,6}`, `benchmarks/kim_stay_level.py` (bench 4) | `los_baselines/` |
| Table `cohort`, Table `allocation_params` | cohort stats, controller settings | `pcr_coco_icu/trace_loader.py`, `configs/` | - |
| Table `main_bedsweep`, Fig `trace_bedsweep`, Fig `trace_crossdataset` | CS-4h and throughput over bed scale 0.40-0.65 | job step 1 `run_trace_experiment.py --bed-sweep ...` | `mimic4_allocation/bedsweep.log` |
| Table `validation` (paired permutation, TOST, bootstrap) | headline +3.3 pp | job step 2 `run_validation.py` | `mimic4_allocation/validation.log` |
| Table `baselines` | seven policies at bed 0.50 | job step 3 `run_p2_table.py` | `p2_baselines.log`, `p2_full_baselines.log` |
| Table `adaptive` | adaptive vs static / dynamic-priority | job step 7 `run_dynprio.py` | `dynprio.log` |
| Fig `trace_frontier` | throughput-timeliness frontier | job step 10 `run_trace_frontier.py` | `frontier.log`, `frontier_bed05_oof.png` |
| Fig `trace_confound` | acuity-LOS confound | job step 9 `check_residual_confound.py` | `confound.log` |
| Table `timeliness` | CS-2h / CS-4h, phases | `jobs/run_job_extras.sh` -> `run_timeliness_probe_residual.py` | `b7_extra/timeliness.log` |
| Fig `trace_losvalue` | predicted vs oracle vs constant LOS | `jobs/run_losceiling_bedsweep.sh` -> `run_losceiling.py` | `losceiling*.log` |
| Table `ablation` | component removal | job step 4 `run_trace_ablation.py` | `ablation.log` |
| Table `robust` | adaptive sub-components | job step 8 `run_robustness.py` | `robustness.log` |
| Table `sensitivity` | coefficient sensitivity, backlog 161 -> 217 h | job step 5 `run_p3_sensitivity.py` | `sensitivity.log` |
| Table `residual_compare` | Residual-A / Residual-B / Full-LOS | job step 9 `run_residual_backlog.py`, `run_validation.py` with `PCR_RESIDUAL_OPTION` | `backlogA/B.log`, `validationB.log`, `b7_extra/fullLOS_*.log` |
| Fig `calibration`, mortality proxy (AUROC 0.750, AUPRC 0.288, Brier 0.084; full 60,371 cohort, `PCR_RESIDUAL_OPTION=B`) | reliability curve | `scripts/run_p4_calibration.py` | `mimic4_allocation/calibration.log` |
| Table `subgroup` | PCR-COCO-only subgroups by acuity, sex, age, care unit, admission type (10 seeds) | job step 10 `run_p4_subgroup.py` | `subgroup.log` |
| Arrival-profile stress test (uniform vs empirical, +3.22 pp) | `PCR_ARRIVAL_MODEL=uniform` | `scripts/run_arrival_stress.py` | `arrival_stress.log` |
| LOS rank agreement (Spearman) and long-stay underestimation | Section VIII-A text | `scripts/check_los_rank.py` | `los_rank.log` |
| Table `subgroup_paired` | paired care-unit / admission-type contrast | `scripts/run_task2_paired_subgroup.py` | `review_checks/task2_paired_subgroup.log` |
| Table `crossdataset` (MIMIC-III replay) | same controller on MIMIC-III | `jobs/run_job_oof_mimic3_rawL1.sh` | `mimic3_allocation/` |
| Unseen / held-out shock schedules, stationary heavy | robustness to schedules | `jobs/run_job_extras.sh` -> `run_p5_unseen.py`, `run_trace_ablation.py --family ""` | `b7_extra/` |
| Fig `shap_global` | LOS-model SHAP | `los_pipeline/src/explainability/shap.py` (via `run_pipeline.py --explain_only`) | - |


## Notes on reported quantities

* **Bed counts (Table `residual_compare`).** The paper lists the Little's-law target B (Appendix B): 99 / 87 / 119 beds at beta = 0.50 for
  Residual-A / Residual-B / Full-LOS. The simulator splits B equally over the care-unit groups present in the cohort and rounds each
  share down, so the simulated pool is 96 / 84 / 114 beds (`evidence/mimic4_allocation/backlogA.log`, `backlogB.log`, `b7_extra/fullLOS_backlog.log`).
* **Held-out shock schedules.** The reported mean gain (+1.8 pp, d = 0.83) averages three schedules: triple wave +2.38 pp,
  prolonged surge +3.33 pp, early spike -0.16 pp (`b7_extra/unseen_schedules.log`). The early-spike schedule shows no gain.
* **Spearman rho** between predicted and recorded LOS in the decision-eligible cohort is 0.38 (`mimic4_allocation/los_rank.log`).
