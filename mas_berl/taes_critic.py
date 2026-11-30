"""TAES equations (Phi), (Psi), (Xi), and (W_dot), with cumulative history.

The sampled Bellman datum is held fixed over one controller interval. Coupled
history and weight ODEs are integrated by adaptive RK4 step doubling. There is
no retained core, datum normalization, weight clipping, or gate on the actor.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np

from .config import ExperimentConfig


class ControllerFailure(RuntimeError):
    """A controller or numerical failure that ends a trial with a diagnostic record."""

    def __init__(self, message: str, diagnostics: dict):
        super().__init__(message)
        self.diagnostics = diagnostics


class CriticIntegrationError(ControllerFailure):
    """A numerical failure while integrating the evaluation weights."""


@dataclass(frozen=True)
class TAESParameters:
    disturbance_penalty: bool = True
    nominal_pair_allocation: bool = True
    bounded_allocation_reference: bool = True
    residual_weighting: bool = True
    historical_integration: bool = True
    safety_constraints: bool = True
    tracking_certificate: bool = True
    tracking_decay_rate: float = 1.0
    tracking_residual: float = 20.0
    feedforward_basis: bool = False
    default_initialization: str = "positive_quadratic"
    safety_alpha1: float = 4.0
    safety_alpha2: float = 4.0
    projection_direction_weight: float = 16.0
    projection_velocity_epsilon: float = 1e-3
    basis_scale: float = 10.0
    residual_power: float = 2.0
    residual_varpi: float = 0.1
    rk4_rtol: float = 1e-6
    rk4_atol: float = 1e-9
    rk4_min_step: float = 1e-9
    rk4_max_attempts: int = 10000


TAES_VARIANTS = {"proposed": {}}


def parameters_for_method(method: str) -> TAESParameters:
    return replace(TAESParameters(), **TAES_VARIANTS[method])


def positive_quadratic_initial_weights(config: ExperimentConfig, basis_scale: float) -> np.ndarray:
    """Positive value initializer from the nominal double-integrator cost.

    S solves A.T S + S A - S B R^-1 B.T S + diag(qp,qv)=0.
    V=Z.T S Z and psi=[|zp|^2/2, zp.zv, |zv|^2/2]/basis_scale.
    """
    R, qp, qv = config.control_weight, config.critic_q_position, config.critic_q_velocity
    s12 = np.sqrt(qp*R)
    s22 = np.sqrt(R*(qv+2*s12))
    s11 = s12*s22/R
    return np.tile(2*basis_scale*np.array([s11, s12, s22]), (config.n_agents, 1))


def method_settings(config: ExperimentConfig, method: str = "proposed") -> dict:
    parameters = parameters_for_method(method)
    feedforward = parameters.feedforward_basis
    return {
        "implementation": "TAES local safety projection and dynamic history",
        "parameters": asdict(parameters_for_method(method)),
        "tracking": {
            "error_coordinates": "direct_reference",
            "reference_signals": ["position", "velocity", "acceleration"] + (["jerk"] if feedforward else []),
            "reference_receivers": "all_agents",
            "uses_tracking_graph": False,
        },
        "shared_method_values": {
            name: getattr(config, name) for name in (
                "control_weight", "critic_q_position", "critic_q_velocity",
                "discount_rate", "game_gamma", "fe_threshold", "critic_gamma",
                "critic_k1", "critic_k2",
            )
        },
        "basis": ("five features: three quadratic, -2*zdot.T*nu(t), and constant 1; all divided by basis_scale"
                  if feedforward else "three quadratic features of (x_i-x_0-rho_i, v_i-v_0), with exact local partial derivatives"),
        "basis_dimension": 5 if feedforward else 3,
        "basis_time_derivative": "exact analytic reference jerk and drift derivative" if feedforward else "reference motion through direct errors",
        "feedforward_initialization": "W4=basis_scale; physical gain one; constant completes the square at initial reference" if feedforward else "disabled",
        "initialization": "positive quadratic value from existing costs by default; explicit zero/random for diagnosis; no HJI oracle",
        "safety": "one three-variable QP per agent; symmetric pair allocation uses nominal corrections when nominal_pair_allocation is true, direct acceleration shares otherwise; bounded_allocation_reference clips only the allocation reference to the current actuator box",
        "safety_gains": "parameters.safety_alpha1/2",
        "projection_metric": "H=R*(I+projection_direction_weight*d*d.T), d=v0/sqrt(||v0||^2+projection_velocity_epsilon^2); experimental G=I; zero direction weight retains the original scalar projection",
        "common_constraints": "unchanged input and componentwise control rate limits",
        "safety_distance": "physical surface clearance from agent and obstacle radii",
        "compatibility_diagnostics": "margin is zero; buffered_value equals physical squared clearance; psi1 uses the TAES gain",
        "learning": "executed acceleration and reconstructed physical disturbance; eta=S; value=W.T psi",
        "cost": "tracking and input costs; subtract gamma^2*||omega||^2 only when disturbance_penalty is true; no obstacle cost",
        "critic_update": "-Gamma*k1*Phi*Xi/sqrt(||Xi||^2+k2^2); no high order learning term",
        "history": ("Phi/Psi initialized at zero once; history and weights retained across local set changes"
                    if parameters.historical_integration else
                    "current datum only: Phi=varphi*sigma*sigma.T, Psi=varphi*sigma*eta; same weight ODE and gains; no accumulated history or FE claim"),
        "forgetting": "removed; retained samples keep their acquisition weights",
        "legacy_forgetting_diagnostic": "taes_forgetting is identically zero for output compatibility",
        "hard_safety_constraints_enabled": parameters.safety_constraints,
        "tracking_certificate": "L=Z.T P Z; P=kron([[2,1],[1,1]], I3); robust derivative <= -c L+beta in every local QP; finite sampling is audited separately",
        "unsafe_ablation_termination": "stop at first sampled nonpositive clearance; preserve failure state and prior samples; no full-horizon metric for an incomplete run",
        "integration": "plant RK4; sample-held learning datum with adaptive RK4",
        "integration_diagnostics": "accepted/rejected steps and start/last accepted ODE states",
    }


class DynamicHistoryCritic:
    def __init__(self, config: ExperimentConfig, initial_weights: np.ndarray,
                 parameters: TAESParameters | None = None):
        self.config = config
        self.parameters = TAESParameters() if parameters is None else parameters
        self.weights = np.asarray(initial_weights, dtype=float).copy()
        self.size = len(self.weights)
        self.phi = np.zeros((self.size, self.size))
        self.psi = np.zeros(self.size)
        self.detected = False
        self.timed_out = False  # TAES has no finite acquisition timeout.
        self.detection_time = np.inf
        self.last_xi_norm = 0.0
        self.last_update_norm = 0.0
        self.last_substeps = 0
        self.last_diagnostics = {}

    @property
    def last_forgetting(self) -> float:
        # Read-only compatibility for archived result readers; no forgetting law.
        return 0.0

    @property
    def lambda_min_core(self) -> float:
        # Legacy output column; its TAES meaning is lambda_min(Phi), not a core.
        return float(np.linalg.eigvalsh(self.phi)[0])

    def pack(self) -> np.ndarray:
        return np.r_[self.phi.ravel(), self.psi, self.weights]

    def unpack(self, state: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = self.size
        return state[:n*n].reshape(n, n), state[n*n:n*n+n], state[n*n+n:]

    def rhs(self, state: np.ndarray, sigma: np.ndarray, eta: float,
            varphi: float) -> np.ndarray:
        phi, psi, weights = self.unpack(state)
        xi = psi + phi @ weights
        xi2 = float(xi @ xi)
        gain = self.config.critic_k1 / np.sqrt(xi2 + self.config.critic_k2**2)
        phi_dot = varphi * np.outer(sigma, sigma)
        psi_dot = varphi * sigma * eta
        if not self.parameters.historical_integration:
            phi_dot = np.zeros_like(phi)
            psi_dot = np.zeros_like(psi)
        return np.r_[
            phi_dot.ravel(),
            psi_dot,
            -self.config.critic_gamma * gain * (phi @ xi),
        ]

    def update(self, time: float, dt: float, sigma: np.ndarray, eta: float,
               varphi: float) -> None:
        if dt <= 0 or not 0 < varphi <= 1:
            raise ValueError("Positive dt and 0 < varphi <= 1 are required")
        sigma = np.asarray(sigma, dtype=float)
        if not np.all(np.isfinite(np.r_[sigma, eta])):
            raise RuntimeError(f"Nonfinite TAES Bellman data at t={time:.6f}")
        if not self.parameters.historical_integration:
            # Replace the integral pair by the current sample, without retaining
            # any old datum or changing the weight law, gain, or RK4 tolerance.
            self.phi = varphi * np.outer(sigma, sigma)
            self.psi = varphi * sigma * eta
        state = self.pack()
        initial_state = state.copy()
        elapsed, step, accepted, rejected = 0.0, float(dt), 0, 0
        smallest_accepted = np.inf
        largest_accepted = 0.0
        error = np.nan
        p = self.parameters

        def snapshot(value):
            phi, psi, weights = self.unpack(value)
            eigenvalues = np.linalg.eigvalsh(0.5*(phi+phi.T))
            xi = psi + phi @ weights
            rhs = self.rhs(value, sigma, eta, varphi)
            return {
                "phi": phi.tolist(), "psi": psi.tolist(), "weights": weights.tolist(),
                "phi_eigenvalues": eigenvalues.tolist(), "xi_norm": float(np.linalg.norm(xi)),
                "weights_norm": float(np.linalg.norm(weights)),
                "weight_derivative_norm": float(np.linalg.norm(rhs[-self.size:])),
                "history_derivative_norm": float(np.linalg.norm(rhs[:self.size*self.size])),
            }

        def diagnostic():
            return {
                "control_time_s": float(time), "requested_interval_s": float(dt),
                "integrated_interval_s": float(elapsed),
                "accepted_steps": accepted, "rejected_steps": rejected,
                "attempts": accepted+rejected,
                "minimum_accepted_step_s": float(smallest_accepted) if accepted else None,
                "maximum_accepted_step_s": float(largest_accepted) if accepted else None,
                "next_step_s": float(step), "last_scaled_error": float(error),
                "sigma": sigma.tolist(), "sigma_norm": float(np.linalg.norm(sigma)),
                "eta": float(eta), "varphi": float(varphi),
                "start": snapshot(initial_state), "last_accepted": snapshot(state),
            }

        def fail(message):
            self.last_diagnostics = diagnostic()
            raise CriticIntegrationError(message, self.last_diagnostics)

        def rk4(y, h):
            k1 = self.rhs(y, sigma, eta, varphi)
            k2 = self.rhs(y + h*k1/2, sigma, eta, varphi)
            k3 = self.rhs(y + h*k2/2, sigma, eta, varphi)
            k4 = self.rhs(y + h*k3, sigma, eta, varphi)
            return y + h*(k1 + 2*k2 + 2*k3 + k4)/6

        for _ in range(p.rk4_max_attempts):
            if elapsed >= dt - 1e-14:
                break
            h = min(step, dt - elapsed)
            try:
                with np.errstate(over="raise", invalid="raise"):
                    full = rk4(state, h)
                    half = rk4(rk4(state, h/2), h/2)
                    scale = p.rk4_atol + p.rk4_rtol * np.maximum(abs(state), abs(half))
                    error = float(np.max(abs(half - full) / (15*scale)))
            except (FloatingPointError, np.linalg.LinAlgError):
                error = np.inf
            if error <= 1.0:
                state = half
                elapsed += h
                accepted += 1
                smallest_accepted = min(smallest_accepted, h)
                largest_accepted = max(largest_accepted, h)
                phi, _, _ = self.unpack(state)
                lam = float(np.linalg.eigvalsh(0.5*(phi + phi.T))[0])
                if not self.detected and lam >= self.config.fe_threshold:
                    self.detected = True
                    self.detection_time = time + elapsed
                step = h * min(2.0, max(0.2, 0.9 * max(error, 1e-15)**(-0.2)))
            else:
                rejected += 1
                step = h * max(0.1, 0.9 * error**(-0.2))
                if step < p.rk4_min_step:
                    fail(f"TAES critic RK4 could not resolve the learning ODE at t={time+elapsed:.6f}")
        if elapsed < dt - 1e-14:
            fail(f"TAES critic RK4 exceeded its numerical work limit at t={time:.6f}")
        phi, psi, weights = self.unpack(state)
        self.phi = 0.5 * (phi + phi.T)
        self.psi, self.weights = psi.copy(), weights.copy()
        if self.lambda_min_core < -1e-8 or not np.all(np.isfinite(state)):
            raise RuntimeError(f"TAES history integration failed its PSD/finite check at t={time:.6f}")
        xi = self.psi + self.phi @ self.weights
        self.last_xi_norm = float(np.linalg.norm(xi))
        self.last_update_norm = float(np.linalg.norm(self.rhs(state, sigma, eta, varphi)[-self.size:]))
        self.last_substeps = accepted
        self.last_diagnostics = diagnostic()
