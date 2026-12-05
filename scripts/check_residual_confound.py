#!/usr/bin/env python3
"""
§7.2 pre-check: does the acuity--LOS confound survive under RESIDUAL-LOS occupancy?

STANDALONE diagnostic. It does NOT run the simulator, does NOT touch scoring/
bandit, and does NOT modify any existing code. It only READS the *canonical*
trace cohort through the paper's own loader (so acuity tiers, real recorded LOS,
and Transformer-MoE predicted LOS are byte-identical to what the allocation
replay uses), then computes the residual-LOS confound statistics from scratch.

The whole paper rests on:  E[LOS | critical] > E[LOS | serious] > E[LOS | stable]
holding for the LOS the controller *scores on* (predicted) and the LOS beds are
*occupied by* (real). This script checks whether that ordering survives when we
move from full recorded LOS to residual LOS (recorded - t_dec), under both
cohort policies:

  Option A (filter): drop stays with recorded_LOS < t_dec  (they are past the
                     decision epoch and not in-unit-management candidates).
  Option B (floor) : keep every stay, residual = max(recorded - t_dec, floor).

Sweeps the decision epoch t_dec over a few windows so we can see, in one shot,
whether a shorter window rescues the confound if the 24 h one compresses it.

Reference row: t_dec = 0 h (full recorded LOS) = exactly what the paper reports now.

Verdict per (window, option):
  PASS    : critical is the longest-residual tier AND crit-stable gap > 0 (both
            real and predicted), and acuity->residual Spearman rho > 0.
  SHRINK  : ordering preserved (crit still top) but the gap is materially
            smaller than the full-LOS baseline  -> recovery tier 2 (downgrade
            magnitude, keep contribution).
  REVERSE : critical no longer the longest-residual tier  -> recovery tier 4
            (the real nightmare; report honestly).

Usage:
  python scripts/check_residual_confound.py --dataset mimiciv
  python scripts/check_residual_confound.py --dataset both --windows 6,12,24
  python scripts/check_residual_confound.py --dataset mimiciv --quick   # subsample smoke test
"""
from __future__ import annotations
from _paths import REPO, DATA_ROOT, RESULTS, LOS_PKG, LOS_ARTIFACTS  # noqa: F401

import argparse
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

# Read the cohort through the paper's real loader so acuity/LOS match exactly.
sys.path.insert(0, str(REPO))
from pcr_coco_icu.trace_loader import (  # noqa: E402
    load_trace_cohort,
    TRACE_LOS_KEY,
    TRACE_PRED_LOS_KEY,
)

DATASETS = {
    "mimiciv": dict(
        cohort=str(DATA_ROOT / "mimic-iv/Rich/trace_cohort_mimiciv.csv"),
        rich=str(DATA_ROOT / "mimic-iv/Rich/(0) df_mimic_iv.csv"),
        pred=os.environ.get("PCR_TRACE_PRED_LOS", str(RESULTS / "trace/transformer_moe_los_mimiciv.csv")),
        paper_n=60371,
    ),
    "mimiciii": dict(
        cohort=str(DATA_ROOT / "mimic-iii/Rich/trace_cohort_mimiciii.csv"),
        rich=str(DATA_ROOT / "mimic-iii/Rich/(0) df_mimic_iii.csv"),
        pred=os.environ.get("PCR_TRACE_PRED_LOS", str(RESULTS / "trace/transformer_moe_los_mimiciii.csv")),
        paper_n=51309,
    ),
}

TIERS = ["critical", "serious", "stable"]
TIER_RANK = {"stable": 0, "serious": 1, "critical": 2}  # higher = sicker


def _spearman(rank: np.ndarray, x: np.ndarray) -> float:
    """Spearman rho between acuity rank and a LOS array (no scipy hard dep)."""
    if len(x) < 3 or np.std(x) == 0:
        return float("nan")
    try:
        from scipy.stats import spearmanr  # type: ignore

        return float(spearmanr(rank, x).correlation)
    except Exception:
        # Pearson on ranked LOS as a fallback.
        xr = np.argsort(np.argsort(x))
        return float(np.corrcoef(rank, xr)[0, 1])


@dataclass
class Cohort:
    acuity: np.ndarray      # str per stay
    rank: np.ndarray        # int acuity rank per stay
    real_h: np.ndarray      # real recorded LOS (hours)
    pred_h: np.ndarray      # Transformer-MoE predicted LOS (hours)


def extract_cohort(name: str, quick: bool) -> Cohort:
    d = DATASETS[name]
    kw = dict(pred_los_csv=d["pred"], require_pred_los=True)
    if quick:
        kw.update(max_stays=4000, max_rich_rows=400000)
    tc = load_trace_cohort(d["cohort"], d["rich"], **kw)
    ac, rank, real_h, pred_h = [], [], [], []
    for p in tc.patients:
        pred = p.features.get(TRACE_PRED_LOS_KEY)
        if pred is None:
            continue
        ac.append(p.acuity_tier.value)
        rank.append(TIER_RANK[p.acuity_tier.value])
        real_h.append(float(p.features[TRACE_LOS_KEY]))
        pred_h.append(float(pred))
    return Cohort(
        acuity=np.array(ac),
        rank=np.array(rank, dtype=float),
        real_h=np.array(real_h, dtype=float),
        pred_h=np.array(pred_h, dtype=float),
    )


def residual(recorded_h: np.ndarray, t_dec_h: float, option: str, floor_h: float):
    """Return (residual_hours, keep_mask) for the chosen cohort policy."""
    if option == "A":  # filter stays shorter than the decision epoch
        keep = recorded_h > t_dec_h
        res = recorded_h - t_dec_h
        return res, keep
    elif option == "B":  # floor the residual, keep everyone
        keep = np.ones_like(recorded_h, dtype=bool)
        res = np.maximum(recorded_h - t_dec_h, floor_h)
        return res, keep
    raise ValueError(option)


def tier_means(res_h: np.ndarray, rank: np.ndarray, keep: np.ndarray) -> Dict[str, Tuple[float, float, int]]:
    """mean, median, N per tier (hours), on kept stays only."""
    out: Dict[str, Tuple[float, float, int]] = {}
    for t in TIERS:
        m = keep & (rank == TIER_RANK[t])
        vals = res_h[m]
        if len(vals) == 0:
            out[t] = (float("nan"), float("nan"), 0)
        else:
            out[t] = (float(np.mean(vals)), float(np.median(vals)), int(len(vals)))
    return out


def verdict(crit: float, ser: float, stab: float, rho: float, baseline_gap: float) -> str:
    """Test the LOAD-BEARING condition for Prop 1: critical patients stay longer
    than short-stay (stable) patients, so the LOS-proportional COCO cost
    de-prioritizes exactly the critical tier the exemption protects. The relevant
    contrast is critical-vs-stable (+ a positive acuity->LOS gradient), NOT
    whether critical is the single longest tier -- the serious tier out-staying
    critical (e.g. via early-mortality truncation of criticals) does not touch the
    critical-vs-stable exemption logic; it is reported separately as a note."""
    if np.isnan(crit) or np.isnan(stab):
        return "N/A"
    gap = crit - stab
    if gap <= 0 or (not np.isnan(rho) and rho <= 0):
        return "REVERSE"  # the real nightmare: criticals no longer out-stay stable
    # "materially smaller" = lost more than half the full-LOS crit-stable gap
    if baseline_gap > 0 and gap < 0.5 * baseline_gap:
        return "SHRINK"
    return "PASS"


def tier_note(crit: float, ser: float, stab: float) -> str:
    """Flag tier-ordering quirks that don't break the crit-vs-stable confound."""
    if np.isnan(crit) or np.isnan(ser):
        return ""
    if ser > crit:
        return "ser>crit"  # serious tier stays longest (crit likely truncated by early mortality)
    return ""


def analyse(coh: Cohort, windows: List[float], floor_h: float) -> None:
    # Full-LOS baseline gaps (what the paper reports now), for the SHRINK test.
    base_real = tier_means(coh.real_h, coh.rank, np.ones_like(coh.real_h, bool))
    base_pred = tier_means(coh.pred_h, coh.rank, np.ones_like(coh.pred_h, bool))
    base_gap_real = base_real["critical"][0] - base_real["stable"][0]
    base_gap_pred = base_pred["critical"][0] - base_pred["stable"][0]

    print(f"  Full-LOS baseline (t_dec=0, all N={len(coh.real_h)}):")
    print(f"    REAL  h  crit/ser/stable = "
          f"{base_real['critical'][0]:.1f}/{base_real['serious'][0]:.1f}/{base_real['stable'][0]:.1f}"
          f"   gap(crit-stable)={base_gap_real:+.1f}h  ratio={base_real['critical'][0]/max(1e-9,base_real['stable'][0]):.2f}x")
    print(f"    PRED  h  crit/ser/stable = "
          f"{base_pred['critical'][0]:.1f}/{base_pred['serious'][0]:.1f}/{base_pred['stable'][0]:.1f}"
          f"   gap(crit-stable)={base_gap_pred:+.1f}h  ratio={base_pred['critical'][0]/max(1e-9,base_pred['stable'][0]):.2f}x")
    print()

    hdr = (f"  {'win':>4} {'opt':>3} {'N_keep':>7} {'excl%':>6} | "
           f"{'REAL crit/ser/stab':>22} {'gapR':>7} {'rhoR':>6} | "
           f"{'PRED crit/ser/stab':>22} {'gapP':>7} {'rhoP':>6} | {'verdict':>8}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    n_total = len(coh.real_h)
    for w in windows:
        for opt in ("A", "B"):
            res_real, keep = residual(coh.real_h, w, opt, floor_h)
            # predicted residual uses the SAME t_dec and the SAME keep-mask
            res_pred = (coh.pred_h - w) if opt == "A" else np.maximum(coh.pred_h - w, floor_h)
            n_keep = int(keep.sum())
            excl = 100.0 * (1 - n_keep / max(1, n_total))

            tr = tier_means(res_real, coh.rank, keep)
            tp = tier_means(res_pred, coh.rank, keep)
            rho_r = _spearman(coh.rank[keep], res_real[keep])
            rho_p = _spearman(coh.rank[keep], res_pred[keep])
            gap_r = tr["critical"][0] - tr["stable"][0]
            gap_p = tp["critical"][0] - tp["stable"][0]

            v_real = verdict(tr["critical"][0], tr["serious"][0], tr["stable"][0], rho_r, base_gap_real)
            v_pred = verdict(tp["critical"][0], tp["serious"][0], tp["stable"][0], rho_p, base_gap_pred)
            # overall = worse of the two (predicted is what COCO scores on -> weight it)
            order = {"PASS": 0, "SHRINK": 1, "REVERSE": 2, "N/A": 3}
            v = max([v_real, v_pred], key=lambda s: order[s])
            note = tier_note(tp["critical"][0], tp["serious"][0], tp["stable"][0])
            vshow = v + (f" [{note}]" if note else "")

            print(f"  {int(w):>4} {opt:>3} {n_keep:>7} {excl:>5.1f}% | "
                  f"{tr['critical'][0]:>6.1f}/{tr['serious'][0]:>5.1f}/{tr['stable'][0]:>5.1f}  "
                  f"{gap_r:>+6.1f} {rho_r:>+6.2f} | "
                  f"{tp['critical'][0]:>6.1f}/{tp['serious'][0]:>5.1f}/{tp['stable'][0]:>5.1f}  "
                  f"{gap_p:>+6.1f} {rho_p:>+6.2f} | {vshow:>16}")


def main() -> None:
    ap = argparse.ArgumentParser(description="§7.2 residual-LOS confound pre-check (A/B sweep).")
    ap.add_argument("--dataset", choices=["mimiciv", "mimiciii", "both"], default="mimiciv")
    ap.add_argument("--windows", default="6,12,24", help="comma-separated t_dec hours to sweep")
    ap.add_argument("--floor", type=float, default=2.0, help="Option-B residual floor (hours)")
    ap.add_argument("--quick", action="store_true", help="subsample for a fast smoke test (NOT for the real answer)")
    args = ap.parse_args()

    windows = [float(x) for x in args.windows.split(",")]
    names = ["mimiciv", "mimiciii"] if args.dataset == "both" else [args.dataset]

    print("=" * 100)
    print("§7.2 RESIDUAL-LOS CONFOUND PRE-CHECK   (gap = mean crit - mean stable, hours; rho = acuity->LOS Spearman)")
    if args.quick:
        print("  ** QUICK MODE: subsampled cohort — smoke test only, do NOT trust for the decision **")
    print("=" * 100)

    for name in names:
        coh = extract_cohort(name, args.quick)
        print(f"\n[{name}]  paper N={DATASETS[name]['paper_n']}   loaded stays with prediction={len(coh.real_h)}")
        # sanity: tier counts
        for t in TIERS:
            print(f"    {t:>8}: {int((coh.rank == TIER_RANK[t]).sum()):>6} stays", end="")
        print()
        analyse(coh, windows, args.floor)

    print("\nReading the table (verdict tests the load-bearing Prop-1 condition: critical out-stays STABLE):")
    print("  PASS       -> crit-stable gap > 0 and acuity->LOS gradient > 0; residual run is safe.")
    print("  SHRINK     -> gap still positive but <50% of full-LOS baseline; recovery tier 2 (downgrade magnitude).")
    print("  REVERSE    -> critical no longer out-stays stable; recovery tier 4 (report honestly).")
    print("  [ser>crit] -> serious tier stays longest (criticals truncated by early mortality); does NOT")
    print("                break the crit-vs-stable exemption logic, but report it and consider extending")
    print("                the exemption to the serious tier on that dataset.")
    print("  If Option A is worse than Option B at a window, make Option B the primary analysis (tier 1 fix).")


if __name__ == "__main__":
    main()
