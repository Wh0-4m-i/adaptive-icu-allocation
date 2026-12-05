from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

import numpy as np

from .data_schemas import AcuityTier, Patient, Resource

# Optional LOS predictor integration (lazy import at runtime).
# Support both package layouts used across local workspaces:
# - los_pipeline.adapters...
# - los_pipeline.los_pipeline.adapters...
try:
    from los_pipeline.adapters.api import LOSPredictor  # type: ignore
    from los_pipeline.adapters.icu_feature_adapter import sim_state_to_los_inputs  # type: ignore
except Exception:  # pragma: no cover - layout-dependent fallback
    try:
        from los_pipeline.los_pipeline.adapters.api import LOSPredictor  # type: ignore
        from los_pipeline.los_pipeline.adapters.icu_feature_adapter import (  # type: ignore
            sim_state_to_los_inputs,
        )
    except Exception:  # pragma: no cover - available when package installed
        LOSPredictor = None  # type: ignore
        sim_state_to_los_inputs = None  # type: ignore


class MortalityModel(ABC):
    """Abstract interface for mortality predictions.

    Real implementations can plug into baseline via this interface.
    """

    @abstractmethod
    def predict_baseline(self, p: Patient) -> float:
        """Predict baseline (untreated) mortality probability in [0,1]."""

    @abstractmethod
    def predict_treated(self, p: Patient, delay_min: float) -> float:
        """Predict treated mortality probability after delay (minutes)."""

    @abstractmethod
    def predict_quantiles(
        self, p: Patient, delay_min: float, qs: Sequence[float] = (0.85, 0.95)
    ) -> Dict[float, float]:
        """Predict quantiles of treated mortality distribution.

        Returns a mapping from quantile to value in [0,1].
        """


class LOSModel(ABC):
    """Abstract interface for LOS predictions."""

    @abstractmethod
    def predict_mean(self, p: Patient, r: Resource) -> float:
        """Predict mean length of stay (LOS) in hours for (patient, resource)."""

    @abstractmethod
    def predict_quantiles(
        self, p: Patient, r: Resource, qs: Sequence[float] = (0.5, 0.9)
    ) -> Dict[float, float]:
        """Predict LOS quantiles (hours)."""


def _resource_los_multiplier(p: Patient, r: Resource) -> float:
    """Operational LOS adjustment for a patient-resource pairing."""
    mult_by_type = {
        "icu_bed": 1.0,
        "vent": 1.35,
        "crrt": 1.9,
        "ecmo": 2.8,
    }
    mult = float(mult_by_type.get(r.rtype.value, 1.0))

    dx = p.diagnosis.lower()
    unit = r.unit.lower()
    if "neuro" in dx and "neuro" in unit:
        mult *= 0.9
    elif dx in {"respiratory_failure", "sepsis"} and "micu" in unit:
        mult *= 0.95

    if p.features.get("isolation", 0.0) > 0.5 and r.capability.get("isolation", False):
        mult *= 0.97

    return max(0.5, mult)


class DummyMortalityModel(MortalityModel):
    """Tier-sensitive mortality model increasing with delay.

    Predicts baseline mortality from severity, and increases treated mortality
    monotonically with delay. Adds small heteroscedastic variance for quantiles.
    """

    def __init__(self, seed: int = 123) -> None:
        self.rng = np.random.default_rng(seed)

    def predict_baseline(self, p: Patient) -> float:
        sev = float(np.clip(p.severity_score, 0.0, 1.0))
        base = 0.1 + 0.7 * sev
        # Acuity adjustment
        if p.acuity_tier == AcuityTier.critical:
            base += 0.1
        elif p.acuity_tier == AcuityTier.stable:
            base -= 0.05
        return float(np.clip(base, 0.0, 1.0))

    def predict_treated(self, p: Patient, delay_min: float) -> float:
        base = self.predict_baseline(p)
        # Immediate treatment benefit (reduces mortality at zero delay)
        benefit0 = {
            AcuityTier.critical: 0.20,
            AcuityTier.serious: 0.12,
            AcuityTier.stable: 0.06,
        }[p.acuity_tier]
        benefit0 *= 0.5 + 0.5 * float(np.clip(p.severity_score, 0.0, 1.0))

        # Delay sensitivity by tier (per hour) — boosted to trigger PCR
        per_hr = {
            AcuityTier.critical: 0.15,
            AcuityTier.serious: 0.08,
            AcuityTier.stable: 0.03,
        }[p.acuity_tier]
        delay_hr = max(0.0, delay_min) / 60.0
        treated = base - benefit0 + per_hr * delay_hr
        return float(np.clip(treated, 0.0, 1.0))

    def predict_quantiles(
        self, p: Patient, delay_min: float, qs: Sequence[float] = (0.85, 0.95)
    ) -> Dict[float, float]:
        mean = self.predict_treated(p, delay_min)
        # Variance grows with mean and delay
        delay_hr = max(0.0, delay_min) / 60.0
        var = 0.02 + 0.03 * mean + 0.01 * delay_hr
        std = float(np.sqrt(var))
        # Approximate quantiles using normal clipped to [0,1]
        # Use SciPy if available; otherwise use simple z-score approximations
        try:
            from scipy.stats import norm  # type: ignore

            z_func = lambda q: float(norm.ppf(q))
        except Exception:
            z_lookup = {0.5: 0.0, 0.85: 1.036, 0.9: 1.282, 0.95: 1.645}

            def z_func(q: float) -> float:
                if q in z_lookup:
                    return z_lookup[q]
                # crude linear interpolation between nearest keys
                keys = sorted(z_lookup)
                for i in range(len(keys) - 1):
                    if keys[i] <= q <= keys[i + 1]:
                        a, b = keys[i], keys[i + 1]
                        za, zb = z_lookup[a], z_lookup[b]
                        t = (q - a) / (b - a)
                        return za * (1 - t) + zb * t
                return 0.0

        out: Dict[float, float] = {}
        for q in qs:
            z = z_func(float(q))
            out[q] = float(np.clip(mean + z * std, 0.0, 1.0))
        return out


class DummyLOSModel(LOSModel):
    """Simple LOS model by resource type and diagnosis with noise.

    Produces monotone quantiles and interpretable means.
    """

    def __init__(self, seed: int = 1234) -> None:
        self.rng = np.random.default_rng(seed)

    def _base_hours(self, r: Resource, diagnosis: str) -> float:
        # Wider LOS distribution for better COCO optimization opportunities
        base_by_type = {
            "icu_bed": 8.0,    # Short-stay: 4-16h
            "vent": 24.0,      # Medium-stay: 12-48h
            "crrt": 72.0,      # Long-stay: 36-144h
            "ecmo": 120.0,     # Very long-stay: 60-240h
        }
        b = base_by_type.get(r.rtype.value, 48.0)
        # Diagnosis creates 3x variation
        if "sepsis" in diagnosis.lower():
            b *= 1.5  # Longer for sepsis
        if "neuro" in diagnosis.lower():
            b *= 1.8  # Much longer for neuro
        return b

    def predict_mean(self, p: Patient, r: Resource) -> float:
        base = self._base_hours(r, p.diagnosis)
        sev = float(np.clip(p.severity_score, 0.0, 1.0))
        mean = base * (0.7 + 0.8 * sev)  # 70% to 150% of base
        # Slight reduction if capability highly matched
        if r.capability.get("isolation", False) and "isolation" in p.features:
            mean *= 0.95
        return max(4.0, float(mean))

    def predict_quantiles(
        self, p: Patient, r: Resource, qs: Sequence[float] = (0.5, 0.9)
    ) -> Dict[float, float]:
        mean = self.predict_mean(p, r)
        # Lognormal-like spread using coefficient of variation
        cv = 0.5
        sigma = np.sqrt(np.log(1 + cv**2))
        mu = np.log(mean) - 0.5 * sigma**2
        try:
            from scipy.stats import lognorm  # type: ignore

            s = sigma
            out: Dict[float, float] = {}
            for q in qs:
                out[q] = float(lognorm(s=s, scale=np.exp(mu)).ppf(q))
            return out
        except Exception:
            # Approximate quantiles of lognormal: exp(mu + sigma*z_q)
            z_lookup = {0.5: 0.0, 0.85: 1.036, 0.9: 1.282, 0.95: 1.645}

            def z_func(q: float) -> float:
                if q in z_lookup:
                    return z_lookup[q]
                keys = sorted(z_lookup)
                for i in range(len(keys) - 1):
                    if keys[i] <= q <= keys[i + 1]:
                        a, b = keys[i], keys[i + 1]
                        za, zb = z_lookup[a], z_lookup[b]
                        t = (q - a) / (b - a)
                        return za * (1 - t) + zb * t
                return 0.0

            out: Dict[float, float] = {}
            for q in qs:
                z = z_func(float(q))
                out[q] = float(np.exp(mu + sigma * z))
        return out


class CalibratedMortalityModel(MortalityModel):
    """Mortality model calibrated from MIMIC-III data.

    Uses logistic regression when coefficients are provided (v2),
    falling back to the legacy 60/40 severity-bucket / acuity blend.
    """

    def __init__(
        self,
        mortality_by_acuity: Dict[str, float],
        mortality_by_severity_bucket: Dict[str, float],
        overall_mortality_rate: float = 0.116,
        seed: int = 123,
        lr_coefficients: Optional[Sequence[float]] = None,
        lr_feature_names: Optional[Sequence[str]] = None,
        lr_scaler_mean: Optional[Sequence[float]] = None,
        lr_scaler_scale: Optional[Sequence[float]] = None,
        delay_slope_scale: float = 1.0,
    ) -> None:
        self.mortality_by_acuity = mortality_by_acuity
        self.mortality_by_severity_bucket = mortality_by_severity_bucket
        self.overall_mortality_rate = overall_mortality_rate
        self.rng = np.random.default_rng(seed)
        # Multiplier on the delay->mortality slope. The slope itself is a
        # counterfactual that observational MIMIC cannot identify (boarding
        # delay is confounded by severity-driven triage), so it is swept as a
        # sensitivity parameter rather than fixed. 1.0 = original sim default.
        self.delay_slope_scale = float(delay_slope_scale)
        # LR params (v2)
        self.lr_coefficients = list(lr_coefficients) if lr_coefficients else []
        self.lr_feature_names = list(lr_feature_names) if lr_feature_names else []
        self.lr_scaler_mean = list(lr_scaler_mean) if lr_scaler_mean else []
        self.lr_scaler_scale = list(lr_scaler_scale) if lr_scaler_scale else []
        self._has_lr = bool(self.lr_coefficients and len(self.lr_coefficients) > 1)

    @staticmethod
    def _severity_bucket(sev: float) -> str:
        if sev < 0.33:
            return "low"
        if sev < 0.66:
            return "medium"
        return "high"

    def _lr_feature_defaults(self) -> Dict[str, float]:
        names = self.lr_feature_names[1:] if self.lr_feature_names[:1] == ["intercept"] else self.lr_feature_names
        defaults: Dict[str, float] = {}
        for idx, name in enumerate(names):
            if idx < len(self.lr_scaler_mean):
                defaults[name] = float(self.lr_scaler_mean[idx])
        return defaults

    def _feature_value(self, p: Patient, name: str, default: float) -> float:
        acuity_map = {
            AcuityTier.critical: 1.0,
            AcuityTier.serious: 0.5,
            AcuityTier.stable: 0.0,
        }
        if name == "severity":
            return float(np.clip(p.severity_score, 0.0, 1.0))
        if name == "acuity_numeric":
            return float(acuity_map.get(p.acuity_tier, 0.0))
        if name == "gender_numeric":
            if "gender_numeric" in p.features:
                return float(p.features["gender_numeric"])
            if "gender" in p.features:
                return float(p.features["gender"])
            return default
        aliases = {
            "meanbp": ("meanbp", "map"),
            "heartrate": ("heartrate", "heart_rate"),
            "resprate": ("resprate", "resp_rate"),
        }
        for key in aliases.get(name, (name,)):
            if key in p.features:
                return float(p.features[key])
        return default

    def _lr_predict(self, p: Patient) -> Optional[float]:
        """Predict mortality using stored LR coefficients.

        Returns None if LR params not available.
        """
        # Strict out-of-fold risk (env-gated in trace_loader): the stay's risk was
        # produced by a proxy fitted WITHOUT that stay, so use it verbatim.
        _oof = p.features.get("_trace_oof_risk")
        if _oof is not None:
            return float(np.clip(_oof, 0.0, 1.0))
        if not self._has_lr:
            return None
        feature_names = self.lr_feature_names[1:] if self.lr_feature_names[:1] == ["intercept"] else self.lr_feature_names
        if not feature_names:
            feature_names = ["severity", "age", "gender_numeric", "acuity_numeric"]
        defaults = self._lr_feature_defaults()
        x = np.array(
            [self._feature_value(p, name, defaults.get(name, 0.0)) for name in feature_names],
            dtype=float,
        )

        # Scale features
        if self.lr_scaler_mean and self.lr_scaler_scale:
            mean = np.array(self.lr_scaler_mean, dtype=float)
            scale = np.array(self.lr_scaler_scale, dtype=float)
            scale = np.where(scale == 0, 1.0, scale)
            x = (x - mean) / scale

        # Logistic regression: sigmoid(intercept + coefs @ x)
        intercept = self.lr_coefficients[0]
        coefs = np.array(self.lr_coefficients[1:], dtype=float)
        logit = intercept + float(coefs @ x)
        prob = 1.0 / (1.0 + np.exp(-logit))
        return float(np.clip(prob, 0.0, 1.0))

    def predict_baseline(self, p: Patient) -> float:
        # Try LR first
        lr_pred = self._lr_predict(p)
        if lr_pred is not None:
            return lr_pred
        # Legacy fallback: 60/40 blend
        sev_bucket = self._severity_bucket(p.severity_score)
        sev_rate = self.mortality_by_severity_bucket.get(sev_bucket, self.overall_mortality_rate)
        acuity_rate = self.mortality_by_acuity.get(p.acuity_tier.value, self.overall_mortality_rate)
        base = 0.6 * sev_rate + 0.4 * acuity_rate
        return float(np.clip(base, 0.0, 1.0))

    def predict_treated(self, p: Patient, delay_min: float) -> float:
        base = self.predict_baseline(p)
        benefit0 = {
            AcuityTier.critical: 0.20,
            AcuityTier.serious: 0.12,
            AcuityTier.stable: 0.06,
        }[p.acuity_tier]
        benefit0 *= 0.5 + 0.5 * float(np.clip(p.severity_score, 0.0, 1.0))

        per_hr = {
            AcuityTier.critical: 0.15,
            AcuityTier.serious: 0.08,
            AcuityTier.stable: 0.03,
        }[p.acuity_tier] * self.delay_slope_scale
        delay_hr = max(0.0, delay_min) / 60.0
        treated = base - benefit0 + per_hr * delay_hr
        return float(np.clip(treated, 0.0, 1.0))

    def predict_quantiles(
        self, p: Patient, delay_min: float, qs: Sequence[float] = (0.85, 0.95)
    ) -> Dict[float, float]:
        mean = self.predict_treated(p, delay_min)
        delay_hr = max(0.0, delay_min) / 60.0
        var = 0.02 + 0.03 * mean + 0.01 * delay_hr
        std = float(np.sqrt(var))
        # Beta distribution centered on mean mortality
        try:
            from scipy.stats import beta as beta_dist  # type: ignore

            # Fit beta params from mean and variance
            m = np.clip(mean, 0.01, 0.99)
            v = min(var, m * (1 - m) * 0.99)
            if v > 0:
                alpha_p = m * (m * (1 - m) / v - 1)
                beta_p = (1 - m) * (m * (1 - m) / v - 1)
                alpha_p = max(0.5, alpha_p)
                beta_p = max(0.5, beta_p)
                out: Dict[float, float] = {}
                for q in qs:
                    out[q] = float(np.clip(beta_dist.ppf(q, alpha_p, beta_p), 0.0, 1.0))
                return out
        except Exception:
            pass
        # Fallback: normal approximation
        z_lookup = {0.5: 0.0, 0.85: 1.036, 0.9: 1.282, 0.95: 1.645}
        out = {}
        for q in qs:
            z = z_lookup.get(q, 1.0)
            out[q] = float(np.clip(mean + z * std, 0.0, 1.0))
        return out


class CalibratedLOSModel(LOSModel):
    """LOS model calibrated from MIMIC-III lognormal fits.

    Uses per-severity-bucket lognormal parameters with resource-type multipliers.
    Supports both 5-bucket and legacy 3-bucket params.
    """

    def __init__(
        self,
        los_lognormal_mu: Dict[str, float],
        los_lognormal_sigma: Dict[str, float],
        seed: int = 1234,
    ) -> None:
        self.los_lognormal_mu = los_lognormal_mu
        self.los_lognormal_sigma = los_lognormal_sigma
        self.rng = np.random.default_rng(seed)
        # Detect whether we have 5-bucket keys
        self._has_5_buckets = "very_low" in los_lognormal_mu

    def _severity_bucket(self, sev: float) -> str:
        """Map severity to bucket. Uses 5 buckets if params available, else 3."""
        if self._has_5_buckets:
            if sev < 0.2:
                return "very_low"
            if sev < 0.4:
                return "low"
            if sev < 0.6:
                return "medium"
            if sev < 0.8:
                return "high"
            return "very_high"
        # Legacy 3-bucket
        if sev < 0.33:
            return "low"
        if sev < 0.66:
            return "medium"
        return "high"

    def _resource_multiplier(self, r: Resource) -> float:
        multipliers = {
            "icu_bed": 1.0,
            "vent": 1.5,
            "crrt": 2.5,
            "ecmo": 4.0,
        }
        return multipliers.get(r.rtype.value, 1.0)

    def predict_mean(self, p: Patient, r: Resource) -> float:
        bucket = self._severity_bucket(p.severity_score)
        mu = self.los_lognormal_mu.get(bucket, 3.5)
        sigma = self.los_lognormal_sigma.get(bucket, 0.9)
        # Lognormal mean = exp(mu + sigma^2/2)
        base_mean = float(np.exp(mu + sigma ** 2 / 2.0))
        mean = base_mean * self._resource_multiplier(r)
        # Diagnosis adjustment
        if "sepsis" in p.diagnosis.lower():
            mean *= 1.3
        if "neuro" in p.diagnosis.lower():
            mean *= 1.5
        return max(4.0, float(mean))

    def predict_quantiles(
        self, p: Patient, r: Resource, qs: Sequence[float] = (0.5, 0.9)
    ) -> Dict[float, float]:
        bucket = self._severity_bucket(p.severity_score)
        mu = self.los_lognormal_mu.get(bucket, 3.5)
        sigma = self.los_lognormal_sigma.get(bucket, 0.9)
        mult = self._resource_multiplier(r)
        # Adjust mu for the multiplier: log(mult * X) = log(mult) + log(X)
        mu_adj = mu + float(np.log(mult))
        try:
            from scipy.stats import lognorm as lognorm_dist  # type: ignore

            out: Dict[float, float] = {}
            for q in qs:
                out[q] = max(4.0, float(lognorm_dist(s=sigma, scale=np.exp(mu_adj)).ppf(q)))
            return out
        except Exception:
            z_lookup = {0.5: 0.0, 0.85: 1.036, 0.9: 1.282, 0.95: 1.645}
            out = {}
            for q in qs:
                z = z_lookup.get(q, 1.0)
                out[q] = max(4.0, float(np.exp(mu_adj + sigma * z)))
            return out


class ConstantLOSModel(LOSModel):
    """LOS ablation model returning a patient-invariant LOS."""

    def __init__(self, hours: float = 24.0) -> None:
        self.hours = float(max(1.0, hours))

    def predict_mean(self, p: Patient, r: Resource) -> float:
        return self.hours

    def predict_quantiles(
        self, p: Patient, r: Resource, qs: Sequence[float] = (0.5, 0.9)
    ) -> Dict[float, float]:
        return {float(q): self.hours for q in qs}


# ------------------------------
# LOS integration glue
# ------------------------------

@dataclass
class Predictors:
    los: Optional["LOSPredictor"] = None


_global_predictors: Optional[Predictors] = None


def init_predictors(los_config_path: str | None = None, artifacts_dir: str | None = None) -> None:
    global _global_predictors
    los = None
    if los_config_path and LOSPredictor is not None:
        los = LOSPredictor(config_path=los_config_path)
        if artifacts_dir:
            los.load(artifacts_dir)
    _global_predictors = Predictors(los=los)


def reset_predictors() -> None:
    global _global_predictors
    _global_predictors = None


def predictor_backend() -> str:
    if not _global_predictors or not _global_predictors.los:
        return "none"
    backend = getattr(_global_predictors.los, "_loaded_artifacts", {}).get("backend")
    return str(backend or "heuristic")


def legacy_estimate_los(p: Patient, r: Resource | None = None) -> float:
    # Fallback: reuse DummyLOSModel behavior lightly and keep resource awareness.
    base = 24.0 * (0.7 + 0.8 * float(np.clip(p.severity_score, 0.0, 1.0)))
    if r is not None:
        base *= _resource_los_multiplier(p, r)
    return float(max(4.0, base))


def _operationalize_external_los(
    raw_hours: float,
    reference_hours: float,
    *,
    for_scoring: bool = False,
) -> float:
    """Map learned LOS onto the simulator's operational scale.

    Two modes:
    * **for_scoring=True** — preserve most of the Transformer-MoE signal so
      COCO cost can discriminate short-stay vs long-stay patients.
    * **for_scoring=False** (default, occupancy) — moderate compression to
      prevent ICU saturation while keeping relative ordering.
    """

    raw = max(4.0, float(raw_hours))
    ref = max(4.0, float(reference_hours))
    ratio = raw / ref
    if for_scoring:
        bounded_ratio = float(np.clip(ratio ** 0.85, 0.40, 4.0))
    else:
        bounded_ratio = float(np.clip(ratio ** 0.55, 0.55, 2.2))
    return float(max(4.0, ref * bounded_ratio))


def predict_los_for_assignment(
    patient: Patient,
    resource: Resource,
    default_model: LOSModel | None = None,
    quantiles: Sequence[float] = (),
    *,
    for_scoring: bool = False,
) -> Dict[str, Any]:
    """Return assignment-aware LOS.

    When *for_scoring=True* the external Transformer-MoE signal is preserved
    so COCO cost can discriminate patients.  When *False* (default) the LOS is
    moderately compressed for occupancy simulation.
    """
    use_external = not isinstance(default_model, ConstantLOSModel)
    if (
        use_external
        and _global_predictors
        and _global_predictors.los
        and sim_state_to_los_inputs is not None
    ):
        ts, static = sim_state_to_los_inputs(patient)
        static = {
            **static,
            "resource_type": resource.rtype.value,
            "resource_unit": resource.unit,
            "resource_resilience": resource.resilience_rank,
            "resource_isolation": float(resource.capability.get("isolation", False)),
        }
        pred = _global_predictors.los.predict(ts, static, return_quantiles=quantiles)
        mult = _resource_los_multiplier(patient, resource)
        reference_mean = (
            default_model.predict_mean(patient, resource)
            if default_model is not None
            else legacy_estimate_los(patient, resource)
        )
        raw_mean = float(pred.get("los_mean", legacy_estimate_los(patient))) * mult
        los_mean = _operationalize_external_los(raw_mean, reference_mean, for_scoring=for_scoring)
        los_q: Dict[float, float] = {}
        for q, v in (pred.get("los_q", {}) or {}).items():
            raw_q = float(v) * mult
            los_q[float(q)] = _operationalize_external_los(raw_q, reference_mean, for_scoring=for_scoring)
        return {"los_mean": los_mean, "los_q": los_q}

    if default_model is not None:
        los_q = default_model.predict_quantiles(patient, resource, qs=quantiles) if quantiles else {}
        return {
            "los_mean": float(max(4.0, default_model.predict_mean(patient, resource))),
            "los_q": {float(q): float(max(4.0, v)) for q, v in los_q.items()},
        }

    return {"los_mean": legacy_estimate_los(patient, resource), "los_q": {}}


def predict_los_for_patient(patient: Patient, quantiles: Sequence[float] = ()) -> Dict[str, Any]:
    """Backward-compatible patient-only helper for older call sites."""
    if not _global_predictors or not _global_predictors.los or sim_state_to_los_inputs is None:
        return {"los_mean": legacy_estimate_los(patient), "los_q": {}}
    ts, static = sim_state_to_los_inputs(patient)
    return _global_predictors.los.predict(ts, static, return_quantiles=quantiles)
