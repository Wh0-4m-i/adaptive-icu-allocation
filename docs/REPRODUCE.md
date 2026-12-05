# Reproducing the results

Hardware used for the paper: one NVIDIA Tesla V100 32 GB (LOS model). The allocation replay is CPU-only
(a 30-seed x 5-schedule sweep over 7 policies takes minutes to hours depending on core count).

## 0. Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PCR_DATA_ROOT=$PWD/data        # see docs/DATA.md
export PCR_RESULTS=$PWD/results
```
Every script resolves paths through `scripts/_paths.py`; override with `PCR_HOME`, `PCR_DATA_ROOT`,
`PCR_RESULTS`, `PCR_LOS_ARTIFACTS_{MIMIC4,MIMIC3,EICU}`.

## 1. Train the CSDI imputer and the Transformer-MoE (one run per dataset)
```bash
python los_pipeline/run_pipeline.py --config configs/los_config_mimiciv.yaml --dataset mimic4
```
Set `PCR_LOS_ARTIFACTS_MIMIC4` to the produced `.../artifacts` directory (imputed arrays, scaler, imputer checkpoint).
Hyperparameters are in `configs/los_config_*.yaml` and follow paper Table 2 for all three datasets
(d_model 128, 8 heads, 2 layers, 4 experts, expert width 128, top-k 2, dropout 0.1, AdamW lr 3e-4,
weight decay 5e-5, batch 128, up to 200 epochs, patience 50, FP16, MAE loss on LOS in days).
The three configs differ only in file names and output paths; every key in them is read by the pipeline.
`random_state` (256) sets the train/validation/test split of the imputer and predictor run, and `scripts/kfold_oof_los.py`
reads the same value from the config, so retrain with these configs before running the out-of-fold step.

## 2. Out-of-fold LOS and fold assignment (5 stay-level folds, seed 42)
```bash
python scripts/kfold_oof_los.py        --dataset mimic4   # writes <tag>_fold_assignment.csv (shared by all later steps)
python scripts/kfold_oof_los_rawL1.py  --dataset mimic4   # primary: L1 loss on LOS in days, best-validation weights restored
```
Outputs `results/trace/oof/mimic4_rawL1_oof_los.csv` and `..._rawL1_kfold_metrics.csv`. Repeat for `mimic3`, `eicu`.
The CSDI imputer is trained once on a fixed split and is not refit per fold (paper Limitations).

## 3. Allocation replay
```bash
bash scripts/jobs/run_job_oof_iv_rawL1.sh      # all MIMIC-IV tables (ordered by headline priority)
bash scripts/jobs/run_job_oof_mimic3_rawL1.sh  # MIMIC-III replay
bash scripts/jobs/run_losceiling_bedsweep.sh   # LOS value: predicted vs oracle vs constant
bash scripts/jobs/run_job_extras.sh            # unseen schedules, timeliness, full-LOS convention
python scripts/run_paired_subgroup.py    # paired subgroup table (needs the env vars below)
```
The jobs export the settings used for every headline number:
```bash
PCR_RESIDUAL_LOS=1 PCR_RESIDUAL_OPTION=A PCR_RESIDUAL_TDEC_H=24 PCR_RESIDUAL_FLOOR_H=2
PCR_TRACE_PRED_LOS=$PCR_RESULTS/trace/oof/mimic4_rawL1_oof_los.csv
PCR_TRACE_OOF_FOLDS=$PCR_RESULTS/trace/oof/mimic4_fold_assignment.csv
```
Seeds are 1000..1029 x the five schedules of `second_shock_family`; policies are paired by (seed, schedule).

## 4. LOS baselines and figures
```bash
for b in 1 2 3 5_3 6; do for d in mimic3 mimic4 eicu; do python benchmarks/run_oof_baseline.py --bench $b --dataset $d; done; done
for d in mimic3 mimic4 eicu; do python benchmarks/kim_stay_level.py --dataset $d; done
python scripts/gen_fig_data.py && python scripts/make_pub_figures.py
```
`run_oof_baseline.py` patches the original baseline scripts (`benchmarks/baselines/`) at run time so they use the
shared folds; the patched copy is saved beside each result for audit.

## Test without data
```bash
python -m unittest discover -s tests -v
```

## Quick check on real data (2 seeds; a few minutes once data are in place)
```bash
PCR_RESIDUAL_LOS=1 PCR_RESIDUAL_OPTION=A PCR_RESIDUAL_TDEC_H=24 PCR_RESIDUAL_FLOOR_H=2 \
PCR_TRACE_PRED_LOS=$PCR_RESULTS/trace/oof/mimic4_rawL1_oof_los.csv \
PCR_TRACE_OOF_FOLDS=$PCR_RESULTS/trace/oof/mimic4_fold_assignment.csv \
python scripts/run_trace_experiment.py --family second_shock_family --bed-sweep 0.50 \
       --seeds 2 --hours 336 --max-stays 100000 --stress extreme --resample
```
Expected: cohort n=53023; PCR-COCO CS-4h about 0.19-0.20 and about +3 pp over PCR-First-COCO; throughput tie.

## Determinism
Replay results are deterministic given the seeds and the prediction file. LOS training is not bit-exact across
GPUs / library versions (AMP, atomics); expect small differences in MAE in the third decimal.
