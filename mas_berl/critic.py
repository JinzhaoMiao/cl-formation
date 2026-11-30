from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import ExperimentConfig


@dataclass
class CriticSnapshot:
    weights: np.ndarray
    lambda_min_core: float
    detected: bool
    timed_out: bool
    detection_time: float
    xi_norm: float
    normalizer: float
    update_norm: float


@dataclass
class RetainedCoreCritic:
    config: ExperimentConfig
    initial_weights: np.ndarray
    update_mode: str = "retained_core"
    normalization_mode: str = "two_signal"
    weights: np.ndarray = field(init=False)
    phi_core: np.ndarray = field(init=False)
    psi_core: np.ndarray = field(init=False)
    detected: bool = field(default=False, init=False)
    timed_out: bool = field(default=False, init=False)
    detection_time: float = field(default=np.inf, init=False)
    last_xi_norm: float = field(default=0.0, init=False)
    last_normalizer: float = field(default=1.0, init=False)
    last_update_norm: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        if self.update_mode not in {"retained_core", "current_only", "core_only"}:
            raise ValueError(f"Unsupported critic update mode {self.update_mode!r}")
        if self.normalization_mode not in {"two_signal", "regressor_only"}:
            raise ValueError(
                f"Unsupported critic normalization mode {self.normalization_mode!r}"
            )
        self.weights = np.asarray(self.initial_weights, dtype=float).copy()
        size = self.weights.size
        self.phi_core = np.zeros((size, size), dtype=float)
        self.psi_core = np.zeros(size, dtype=float)

    @property
    def lambda_min_core(self) -> float:
        return float(np.linalg.eigvalsh(self.phi_core)[0])

    def normalized_pair(
        self, sigma: np.ndarray, eta: float
    ) -> tuple[np.ndarray, float, float]:
        denominator = 1.0 + self.config.normalizer_sigma * float(sigma @ sigma)
        if self.normalization_mode == "two_signal":
            denominator += self.config.normalizer_eta * float(eta**2)
        factor = 1.0 / denominator
        return factor * sigma, factor * float(eta), factor

    def update(self, time: float, dt: float, sigma: np.ndarray, eta: float) -> CriticSnapshot:
        bar_sigma, bar_eta, normalizer = self.normalized_pair(sigma, eta)
        outer = np.outer(bar_sigma, bar_sigma)
        pair = bar_sigma * bar_eta

        acquiring = not self.detected and not self.timed_out
        if acquiring:
            self.phi_core += dt * outer
            self.psi_core += dt * pair
            if self.lambda_min_core >= self.config.fe_threshold:
                self.detected = True
                self.detection_time = float(time)
            elif time + dt >= self.config.acquisition_window:
                self.timed_out = True

        if self.detected:
            if self.update_mode == "core_only":
                phi = self.phi_core
                psi = self.psi_core
            else:
                current_gain = self.config.critic_current_data_gain
                if current_gain <= 0.0:
                    raise ValueError("critic_current_data_gain must be positive")
            if self.update_mode == "current_only":
                # The acquisition matrix still detects finite excitation, but
                # the ablation excludes the frozen core from the update.
                phi = current_gain * outer
                psi = current_gain * pair
            elif self.update_mode == "retained_core":
                phi = self.phi_core + current_gain * outer
                psi = self.psi_core + current_gain * pair
            xi = psi + phi @ self.weights
            xi_norm = float(np.linalg.norm(xi))
            gain = (
                self.config.critic_k1
                / np.sqrt(xi_norm**2 + self.config.critic_k2**2)
                + self.config.critic_k3 * xi_norm**2
            )
            weight_dot = -self.config.critic_gamma * gain * (phi @ xi)
            self.weights += dt * weight_dot
            lower_weight = (
                0.0 if self.config.critic_nonnegative_projection else -self.config.critic_weight_limit
            )
            self.weights = np.clip(
                self.weights,
                lower_weight,
                self.config.critic_weight_limit,
            )
            self.last_xi_norm = xi_norm
            self.last_update_norm = float(np.linalg.norm(weight_dot))
        else:
            self.last_update_norm = 0.0

        self.last_normalizer = normalizer
        return self.snapshot()

    def snapshot(self) -> CriticSnapshot:
        return CriticSnapshot(
            weights=self.weights.copy(),
            lambda_min_core=self.lambda_min_core,
            detected=self.detected,
            timed_out=self.timed_out,
            detection_time=self.detection_time,
            xi_norm=self.last_xi_norm,
            normalizer=self.last_normalizer,
            update_norm=self.last_update_norm,
        )
