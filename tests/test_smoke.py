"""End-to-end smoke tests on a synthetic cohort (no PhysioNet data needed).

    python -m unittest discover -s tests -v        # or: pytest tests

They check that the code runs and behaves sanely (finite metrics, determinism, paired policies),
not that the paper's numbers are reproduced; that requires the real data (docs/REPRODUCE.md).
"""
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Settings used for every headline number in the paper (set before importing the package).
os.environ.update(PCR_RESIDUAL_LOS="1", PCR_RESIDUAL_OPTION="A",
                  PCR_RESIDUAL_TDEC_H="24", PCR_RESIDUAL_FLOOR_H="2")

from make_synthetic_data import make  # noqa: E402
from pcr_coco_icu.simulator import (  # noqa: E402
    STRESS_PRESETS, resolve_load_schedule, resolve_load_schedule_family, run_simulation,
)
from pcr_coco_icu.trace_loader import load_trace_cohort  # noqa: E402

CS4 = "critical_served_within_4h_rate"
THR = "avg_patients_per_hour"


class SmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        d = make(cls._tmp.name, n_stays=500)
        os.environ["PCR_TRACE_OOF_FOLDS"] = str(d / "fold_assignment.csv")
        cls.cohort = load_trace_cohort(str(d / "trace_cohort.csv"), str(d / "rich.csv"),
                                       pred_los_csv=str(d / "pred_los.csv"), require_pred_los=True)
        name = list(resolve_load_schedule_family("second_shock_family"))[0]
        cls.sched = resolve_load_schedule(name)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _run(self, policy, seed=1000):
        return run_simulation(hours=96, seed=seed, policy=policy, load_schedule=self.sched,
                              stress=STRESS_PRESETS["extreme"], collect_timeseries=True,
                              trace_cohort=self.cohort, trace_bed_scale=0.5,
                              trace_use_pred_los=True, trace_resample=True)

    def test_cohort_loaded_with_acuity_tiers(self):
        self.assertGreater(len(self.cohort.patients), 100)
        tiers = {str(getattr(p.acuity_tier, "value", p.acuity_tier)).lower() for p in self.cohort.patients}
        self.assertTrue(tiers <= {"critical", "serious", "stable"}, tiers)
        self.assertGreaterEqual(len(tiers), 2)

    def test_policies_produce_finite_metrics(self):
        for policy in (None, "pcr_first_coco", "spt", "acuity_fcfs"):
            r = self._run(policy)
            for k in (CS4, THR):
                self.assertTrue(math.isfinite(float(r[k])), (policy, k))
            self.assertGreater(float(r[THR]), 0.0, policy)
            self.assertTrue(0.0 <= float(r[CS4]) <= 1.0, policy)

    def test_deterministic_given_seed(self):
        a, b = self._run(None, seed=7), self._run(None, seed=7)
        self.assertEqual(float(a[CS4]), float(b[CS4]))
        self.assertEqual(float(a[THR]), float(b[THR]))


if __name__ == "__main__":
    unittest.main()
