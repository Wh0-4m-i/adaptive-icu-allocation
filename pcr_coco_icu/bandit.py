from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .config import BanditConfig


def regime_from_occupancy(occ: float, cutoffs: Tuple[float, float, float]) -> str:
    a, b, c = cutoffs
    if occ < a:
        return "light"
    if occ < b:
        return "moderate"
    if occ < c:
        return "heavy"
    return "crisis"


def effective_load_signal(
    occupancy: float,
    queue_depth: float,
    critical_pressure: float,
    pcr_backlog: float,
    arrival_ratio: float = 1.0,
    queue_growth: float = 0.0,
    resource_fraction: float = 1.0,
    los_multiplier: float = 1.0,
) -> float:
    queue_signal = min(1.25, float(queue_depth) / 10.0)
    critical_signal = min(1.25, float(critical_pressure) + 0.08 * float(pcr_backlog))
    capacity_shock = min(1.25, max(0.0, 1.0 - float(resource_fraction)) * 2.5)
    los_stretch = min(1.25, max(0.0, float(los_multiplier) - 1.0) * 1.6)
    transition_signal = min(
        1.25,
        0.65 * abs(float(arrival_ratio) - 1.0)
        + 0.08 * float(max(0.0, queue_growth))
        + 0.20 * capacity_shock
        + 0.18 * los_stretch,
    )
    composite = (
        0.55 * float(occupancy)
        + 0.25 * queue_signal
        + 0.35 * critical_signal
        + 0.20 * capacity_shock
        + 0.20 * los_stretch
        + 0.15 * transition_signal
    )
    return float(max(float(occupancy), composite))


def context_vector(
    hour: int,
    occupancy: float,
    arrival_rate: float,
    queue_depth: float,
    critical_pressure: float,
    pcr_backlog: float,
    arrival_ratio: float = 1.0,
    queue_growth: float = 0.0,
    resource_fraction: float = 1.0,
    los_multiplier: float = 1.0,
    post_shift_phase: float = 0.0,
    late_recovery_phase: float = 0.0,
) -> np.ndarray:
    t = float(hour % 24)
    return np.array(
        [
            float(np.clip(occupancy, 0.0, 2.0)),
            float(np.clip(arrival_rate, 0.0, 10.0)),
            float(np.clip(queue_depth, 0.0, 50.0)),
            float(np.clip(critical_pressure, 0.0, 1.5)),
            float(np.clip(pcr_backlog, 0.0, 20.0)),
            float(np.clip(arrival_ratio, 0.25, 3.0)),
            float(np.clip(queue_growth, 0.0, 20.0)),
            float(np.clip(resource_fraction, 0.25, 1.0)),
            float(np.clip(los_multiplier, 0.5, 3.0)),
            float(np.clip(post_shift_phase, 0.0, 1.0)),
            float(np.clip(late_recovery_phase, 0.0, 1.0)),
            np.sin(2 * np.pi * t / 24.0),
            np.cos(2 * np.pi * t / 24.0),
        ],
        dtype=float,
    )


@dataclass
class RegimePosterior:
    mu: np.ndarray
    Sigma: np.ndarray
    arm_counts: np.ndarray
    arm_reward_sums: np.ndarray
    last_arm_idx: int = -1
    X: List[np.ndarray] = field(default_factory=list)
    y: List[float] = field(default_factory=list)


class PCRCocoBandit:
    """Contextual bandit choosing among a few meta-policy families.

    Each family is anchored to a strong static heuristic such as fixed-weight or
    PCR-first behavior, then adapted online to the current load context.
    """

    def __init__(self, cfg: BanditConfig, seed: int = 123) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self._regimes: Dict[str, RegimePosterior] = {}
        # Feature dimension = len(context)*len(weight)
        self._d_ctx = 13
        self._d_w = 4
        self._d = self._d_ctx * self._d_w
        self._lambda0 = 1.0
        self._lr = cfg.lr_init

        # Compute warm-start prior mean if calibrated weights provided
        self._warm_mu0: np.ndarray | None = None
        if cfg.warm_start_weights:
            # Use a neutral context vector (mid-range occupancy, moderate arrival)
            neutral_ctx = context_vector(
                hour=12,
                occupancy=0.7,
                arrival_rate=2.0,
                queue_depth=5.0,
                critical_pressure=0.3,
                pcr_backlog=2.0,
                arrival_ratio=1.0,
                queue_growth=0.5,
                resource_fraction=1.0,
                los_multiplier=1.0,
                post_shift_phase=0.0,
                late_recovery_phase=0.0,
            )
            phi_sum = np.zeros(self._d)
            for w in cfg.warm_start_weights:
                phi_sum += np.kron(neutral_ctx, np.array(w, dtype=float))
            # Bias the posterior toward strong static heuristics without fixing it there.
            self._warm_mu0 = (
                phi_sum / len(cfg.warm_start_weights) * float(cfg.warm_start_strength)
            )

    def _posterior(self, regime: str) -> RegimePosterior:
        if regime not in self._regimes:
            if self._warm_mu0 is not None:
                mu0 = self._warm_mu0.copy()
            else:
                mu0 = np.zeros(self._d)
            Sigma0 = np.eye(self._d) * self._lambda0
            n_arms = len(self.cfg.weight_library)
            self._regimes[regime] = RegimePosterior(
                mu=mu0,
                Sigma=Sigma0,
                arm_counts=np.zeros(n_arms, dtype=float),
                arm_reward_sums=np.zeros(n_arms, dtype=float),
            )
        return self._regimes[regime]

    def _phi(self, x: np.ndarray, w: Tuple[float, float, float, float]) -> np.ndarray:
        wv = np.array(w, dtype=float)
        return np.kron(x, wv)

    @staticmethod
    def _normalize_weights(w: np.ndarray) -> Tuple[float, float, float, float]:
        w = np.maximum(w, 0.0)
        total = float(w.sum())
        if total <= 0.0:
            return (1.0, 0.0, 0.0, 0.0)
        w = w / total
        return tuple(float(v) for v in w)

    def _contextualize_family(
        self,
        family_idx: int,
        effective_load: float,
        critical_pressure: float,
        pcr_backlog: float,
        queue_depth: float,
        arrival_ratio: float,
        queue_growth: float,
        resource_fraction: float,
        los_multiplier: float,
        post_shift_phase: float,
        late_recovery_phase: float,
    ) -> Tuple[float, float, float, float]:
        """Contextually adapt the family's base weights to current conditions.

        Higher-amplitude shifts than before so that different families produce
        meaningfully different behaviour under regime transitions.
        """
        w = np.array(self.cfg.weight_library[family_idx], dtype=float)
        strain = min(2.0, max(float(critical_pressure), max(0.0, float(effective_load) - 0.50))
                      + min(1.0, 0.06 * float(pcr_backlog))
                      + min(0.8, 0.03 * float(queue_depth)))
        capacity_shock = min(1.25, max(0.0, 1.0 - float(resource_fraction)) * 2.5)
        los_stretch = min(1.25, max(0.0, float(los_multiplier) - 1.0) * 1.6)
        surge = max(0.0, float(arrival_ratio) - 1.0)
        shock = min(2.5, capacity_shock + los_stretch + 0.5 * surge)

        if family_idx == 0:
            # utility-dominant: stay utility-focused, slight COCO boost under shock
            w[0] *= 1.0 + 0.15 * max(0.0, 1.0 - strain)
            w[2] *= 1.0 + 0.50 * shock
        elif family_idx == 1:
            # balanced: shift toward PCR under pressure, COCO under shock
            w[1] *= 1.0 + 0.80 * strain
            w[2] *= 1.0 + 0.70 * shock
        elif family_idx == 2:
            # COCO/throughput-dominant: strongly boost COCO under shock
            w[2] *= 1.0 + 1.20 * shock + 0.30 * strain
            w[0] *= max(0.3, 1.0 - 0.40 * shock)
        elif family_idx == 3:
            # PCR/crisis-dominant: strongly boost PCR under pressure
            w[1] *= 1.0 + 1.20 * strain + 0.30 * surge
            w[2] *= max(0.3, 1.0 - 0.30 * strain)
        elif family_idx == 4:
            # crisis + throughput: boost both PCR and COCO
            w[1] *= 1.0 + 0.80 * strain
            w[2] *= 1.0 + 0.80 * shock
            w[0] *= max(0.2, 1.0 - 0.30 * strain - 0.20 * shock)
        else:
            # family 5: utility + COCO blend
            w[0] *= 1.0 + 0.20 * max(0.0, 1.0 - strain)
            w[2] *= 1.0 + 0.60 * shock

        return self._normalize_weights(w)

    def policy_mix_profile(
        self,
        family_idx: int,
        effective_load: float,
        critical_pressure: float,
        pcr_backlog: float,
        queue_depth: float,
        arrival_ratio: float,
        queue_growth: float,
        resource_fraction: float,
        los_multiplier: float,
        post_shift_phase: float,
        late_recovery_phase: float,
    ) -> Dict[str, float]:
        """Return adaptive/fixed/pcr_first mix for the chosen family.

        Simplified: family-specific base profiles with moderate contextual
        shifts.  No hard caps that crush PCR share to near-zero.
        """
        pressure = max(float(critical_pressure), max(0.0, float(effective_load) - 0.55))
        capacity_shock = min(1.25, max(0.0, 1.0 - float(resource_fraction)) * 2.5)
        los_stretch = min(1.25, max(0.0, float(los_multiplier) - 1.0) * 1.6)
        shock = min(2.0, capacity_shock + los_stretch)
        strain = min(2.0, pressure + 0.06 * float(pcr_backlog) + 0.03 * float(queue_depth))

        # Family-specific base profiles [adaptive, fixed, pcr_first]
        profiles = {
            0: np.array([0.55, 0.35, 0.10], dtype=float),  # utility-dominant
            1: np.array([0.50, 0.30, 0.20], dtype=float),  # balanced
            2: np.array([0.60, 0.25, 0.15], dtype=float),  # COCO/throughput
            3: np.array([0.35, 0.20, 0.45], dtype=float),  # PCR/crisis — high pcr_first
            4: np.array([0.45, 0.20, 0.35], dtype=float),  # crisis + throughput
            5: np.array([0.55, 0.30, 0.15], dtype=float),  # utility + COCO
        }
        mix = profiles.get(family_idx, profiles[1]).copy()

        # Under shock/strain: boost adaptive, suppress fixed
        mix[0] *= 1.0 + 0.40 * shock + 0.25 * strain
        mix[1] *= max(0.3, 1.0 - 0.30 * shock - 0.15 * strain)
        # PCR share: boost under crisis pressure, slight suppress under shock
        mix[2] *= 1.0 + 0.50 * pressure - 0.15 * shock

        mix = np.maximum(mix, 0.0)
        total = float(mix.sum())
        if total <= 0.0:
            mix = np.array([0.50, 0.30, 0.20])
            total = float(mix.sum())
        mix = mix / total

        return {
            "adaptive": float(mix[0]),
            "fixed": float(mix[1]),
            "pcr_first": float(mix[2]),
        }

    def choose_weights(
        self,
        hour: int,
        occupancy: float,
        arrival_rate: float,
        queue_depth: float,
        critical_pressure: float = 0.0,
        pcr_backlog: float = 0.0,
        arrival_ratio: float = 1.0,
        queue_growth: float = 0.0,
        resource_fraction: float = 1.0,
        los_multiplier: float = 1.0,
        post_shift_phase: float = 0.0,
        late_recovery_phase: float = 0.0,
    ) -> Tuple[int, Tuple[float, float, float, float], Dict[str, float]]:
        # P2 ablation: contextual bandit WITHOUT regime awareness. Blind the
        # controller to the congestion-regime / shock / transition structure by
        # neutralising those context inputs and collapsing to a single shared
        # posterior (below). Base congestion (occupancy, queue, critical
        # pressure) and per-patient features are retained, so this remains a
        # genuine contextual bandit --- it simply cannot condition on regime.
        no_regime = os.environ.get("PCR_BANDIT_NO_REGIME", "0") == "1"
        if no_regime:
            arrival_ratio = 1.0
            queue_growth = 0.0
            resource_fraction = 1.0
            los_multiplier = 1.0
            post_shift_phase = 0.0
            late_recovery_phase = 0.0
        x = context_vector(
            hour,
            occupancy,
            arrival_rate,
            queue_depth,
            critical_pressure,
            pcr_backlog,
            arrival_ratio,
            queue_growth,
            resource_fraction,
            los_multiplier,
            post_shift_phase,
            late_recovery_phase,
        )
        effective_load = effective_load_signal(
            occupancy,
            queue_depth,
            critical_pressure,
            pcr_backlog,
            arrival_ratio,
            queue_growth,
            resource_fraction,
            los_multiplier,
        )
        regime = regime_from_occupancy(effective_load, self.cfg.regimes)
        # P2 ablation: contextual bandit WITHOUT regime awareness. Collapse to a
        # single shared posterior (no load-regime conditioning); the regime and
        # transition acquisition bonuses are zeroed below. The bandit still
        # learns weights from reward via the patient/context features.
        no_regime = os.environ.get("PCR_BANDIT_NO_REGIME", "0") == "1"
        if no_regime:
            regime = "stationary"
        post = self._posterior(regime)
        mu, Sigma = post.mu, post.Sigma

        # Thompson sample (fall back to the posterior mean if the covariance is
        # numerically degenerate, e.g. under extreme reward-weight settings).
        try:
            theta_ts = self.rng.multivariate_normal(mean=mu, cov=Sigma, check_valid="ignore")
        except np.linalg.LinAlgError:
            Sigma_r = np.asarray(Sigma, dtype=float) + 1e-6 * np.eye(len(mu))
            try:
                theta_ts = self.rng.multivariate_normal(mean=mu, cov=Sigma_r, check_valid="ignore")
            except np.linalg.LinAlgError:
                theta_ts = np.asarray(mu, dtype=float)
        # Exploration ramps with occupancy, but remains exploitative against strong heuristics.
        occ = float(np.clip(effective_load, 0.0, 1.5))
        h = float(np.clip((occ - 0.6) / 0.4, 0.0, 1.0))
        beta = self.cfg.beta * (0.35 + 0.45 * h)

        # Keep search focused on arms that match the current load regime.
        hint_indices = set(self.cfg.regime_hints.get(regime, []))
        candidate_indices = set(hint_indices) if hint_indices else set(
            range(len(self.cfg.weight_library))
        )
        if post.last_arm_idx >= 0:
            candidate_indices.add(post.last_arm_idx)
        seen_mask = post.arm_counts > 0
        if np.any(seen_mask):
            empirical_means = np.full(len(self.cfg.weight_library), -np.inf, dtype=float)
            empirical_means[seen_mask] = (
                post.arm_reward_sums[seen_mask] / np.maximum(post.arm_counts[seen_mask], 1.0)
            )
            candidate_indices.add(int(np.argmax(empirical_means)))

        scores: List[float] = []
        contextual_weights: List[Tuple[float, float, float, float]] = []
        policy_mixes: List[Dict[str, float]] = []
        for i, _ in enumerate(self.cfg.weight_library):
            if i not in candidate_indices:
                scores.append(float("-inf"))
                contextual_weights.append((1.0, 0.0, 0.0, 0.0))
                policy_mixes.append({"adaptive": 1.0, "fixed": 0.0, "pcr_first": 0.0})
                continue
            w = self._contextualize_family(
                i,
                effective_load=effective_load,
                critical_pressure=critical_pressure,
                pcr_backlog=pcr_backlog,
                queue_depth=queue_depth,
                arrival_ratio=arrival_ratio,
                queue_growth=queue_growth,
                resource_fraction=resource_fraction,
                los_multiplier=los_multiplier,
                post_shift_phase=post_shift_phase,
                late_recovery_phase=late_recovery_phase,
            )
            contextual_weights.append(w)
            mix = self.policy_mix_profile(
                i,
                effective_load=effective_load,
                critical_pressure=critical_pressure,
                pcr_backlog=pcr_backlog,
                queue_depth=queue_depth,
                arrival_ratio=arrival_ratio,
                queue_growth=queue_growth,
                resource_fraction=resource_fraction,
                los_multiplier=los_multiplier,
                post_shift_phase=post_shift_phase,
                late_recovery_phase=late_recovery_phase,
            )
            policy_mixes.append(mix)
            phi = self._phi(x, w)
            posterior_mean = float(phi @ mu)
            ucb = float(phi @ mu + beta * np.sqrt(max(0.0, phi @ Sigma @ phi)))
            ts = float(phi @ theta_ts)
            w1, w2, w3, w4 = w
            pcr_pressure = max(float(critical_pressure), max(0.0, effective_load - 0.55))
            capacity_shock = min(1.25, max(0.0, 1.0 - float(resource_fraction)) * 2.5)
            los_stretch = min(1.25, max(0.0, float(los_multiplier) - 1.0) * 1.6)
            transition_strength = min(
                1.5,
                0.55 * abs(float(arrival_ratio) - 1.0)
                + 0.08 * float(max(0.0, queue_growth))
                + 0.28 * capacity_shock
                + 0.25 * los_stretch,
            )
            phase_focus = 0.55 * float(post_shift_phase) + 0.45 * float(late_recovery_phase)
            utility_prior = 0.18 * w1 * max(0.0, 1.0 - effective_load) + 0.06 * w1 * pcr_pressure
            pcr_prior = pcr_pressure * (2.0 * w2 - 0.18 * w3 + 0.15 * w1) - (
                0.35 * (capacity_shock + los_stretch) * max(0.0, w2 - 0.8)
            )
            coco_shock_bonus = (
                0.34 * capacity_shock + 0.28 * los_stretch
            ) * max(0.0, w3 - 0.22 * w2)
            regime_bonus = 0.4 if i in hint_indices else 0.0
            backlog_bonus = 0.10 * pcr_backlog * max(0.0, w2 - 0.25 * w3)
            wait_bonus = 0.55 * pcr_pressure * max(0.0, w2 - 0.10 * w4 + 0.08 * w1)
            transition_bonus = 0.0
            if i in {1, 2}:
                transition_bonus += (
                    0.52 * transition_strength
                    + 0.20 * (capacity_shock + los_stretch)
                    + 0.30 * phase_focus
                    + 0.08 * min(1.5, pcr_backlog)
                )
            if i in {3, 4}:
                transition_bonus -= (
                    0.50 * transition_strength
                    + 0.34 * (capacity_shock + los_stretch)
                    + 0.50 * phase_focus
                    + 0.22 * max(0.0, pcr_pressure - 0.25)
                )
            if post.arm_counts[i] > 0:
                empirical_mean = float(post.arm_reward_sums[i] / post.arm_counts[i])
            else:
                empirical_mean = 0.0
            empirical_bonus = self.cfg.empirical_reward_weight * empirical_mean
            stickiness = (
                self.cfg.stickiness_bonus * (1.0 + 0.5 * critical_pressure)
                if i == post.last_arm_idx
                else 0.0
            )
            if no_regime:
                coco_shock_bonus = 0.0
                regime_bonus = 0.0
                transition_bonus = 0.0
            s = (
                0.15 * ts
                + 0.65 * posterior_mean
                + 0.20 * ucb
                + utility_prior
                + pcr_prior
                + coco_shock_bonus
                + regime_bonus
                + backlog_bonus
                + wait_bonus
                + transition_bonus
                + empirical_bonus
                + stickiness
            )
            scores.append(s)
        idx = int(np.argmax(scores))
        return idx, contextual_weights[idx], policy_mixes[idx]

    def update(
        self,
        hour: int,
        occupancy: float,
        arrival_rate: float,
        queue_depth: float,
        critical_pressure: float,
        pcr_backlog: float,
        arrival_ratio: float,
        queue_growth: float,
        resource_fraction: float,
        los_multiplier: float,
        post_shift_phase: float,
        late_recovery_phase: float,
        weight_idx: int,
        reward: float,
    ) -> None:
        x = context_vector(
            hour,
            occupancy,
            arrival_rate,
            queue_depth,
            critical_pressure,
            pcr_backlog,
            arrival_ratio,
            queue_growth,
            resource_fraction,
            los_multiplier,
            post_shift_phase,
            late_recovery_phase,
        )
        regime = regime_from_occupancy(
            effective_load_signal(
                occupancy,
                queue_depth,
                critical_pressure,
                pcr_backlog,
                arrival_ratio,
                queue_growth,
                resource_fraction,
                los_multiplier,
            ),
            self.cfg.regimes,
        )
        post = self._posterior(regime)
        effective_load = effective_load_signal(
            occupancy,
            queue_depth,
            critical_pressure,
            pcr_backlog,
            arrival_ratio,
            queue_growth,
            resource_fraction,
            los_multiplier,
        )
        w = self._contextualize_family(
            weight_idx,
            effective_load=effective_load,
            critical_pressure=critical_pressure,
            pcr_backlog=pcr_backlog,
            queue_depth=queue_depth,
            arrival_ratio=arrival_ratio,
            queue_growth=queue_growth,
            resource_fraction=resource_fraction,
            los_multiplier=los_multiplier,
            post_shift_phase=post_shift_phase,
            late_recovery_phase=late_recovery_phase,
        )
        phi = self._phi(x, w)
        post.arm_counts[weight_idx] += 1.0
        post.arm_reward_sums[weight_idx] += float(reward)
        post.last_arm_idx = weight_idx
        post.X.append(phi)
        post.y.append(float(reward))

        if len(post.X) >= self.cfg.W:
            X = np.vstack(post.X)
            y = np.array(post.y)
            # Scale observation contribution by learning rate
            X_scaled = X * self._lr
            # Bayesian ridge posterior with sigma^2=1 and prior lambda0*I
            XtX = X_scaled.T @ X_scaled
            precision = XtX + self._lambda0 * np.eye(self._d)
            Sigma = np.linalg.pinv(precision)
            mu = Sigma @ X_scaled.T @ y
            post.mu = mu
            post.Sigma = Sigma
            post.X.clear()
            post.y.clear()
            # Decay learning rate after each batch update
            if self.cfg.lr_schedule == "decay":
                self._lr = max(0.01, self._lr * self.cfg.lr_decay)
