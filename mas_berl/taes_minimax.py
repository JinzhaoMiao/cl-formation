"""Continuous constrained minimax learning, implemented by projected RK4.

Retained state and reference data are fixed while residuals, gradients and
the regularized metric are reevaluated at every RK4 stage. The plant and
local safety controller retain their existing equations and parameters.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import numpy as np
from scipy.optimize import minimize

from .dynamics import drag_acceleration
from .taes_controller import TAESController
from .taes_critic import DynamicHistoryCritic, parameters_for_method, CriticIntegrationError, method_settings as legacy_method_settings


@dataclass(frozen=True)
class ReplaySettings:
    initial_scale: float = .05
    basis_scale: float = 1.
    sample_period: float = .2
    maximum_samples: int = 2000  # Initial allocation; all history is retained.
    minimum_samples: int = 3
    learning_rate: float = 5.
    integration_step: float = .02
    integration_rtol: float = 1e-5
    integration_atol: float = 1e-8
    regularization: float = 1e-4
    regularization_floor: float = 1e-3
    weight_radius: float = 9999.
    projection_tolerance: float = 1e-7
    history: bool = True
    residual_weighting: bool = True
    frozen: bool = False

    def __post_init__(self):
        for value in (self.basis_scale, self.sample_period, self.learning_rate,
                      self.integration_step, self.integration_rtol, self.integration_atol, self.regularization,
                      self.regularization_floor, self.weight_radius,
                      self.projection_tolerance):
            if not np.isfinite(value) or value <= 0:
                raise ValueError("finite positive learning parameters required")
        if self.maximum_samples < 1 or self.minimum_samples < 1:
            raise ValueError("sample counts must be positive")


SETTINGS = ReplaySettings()
OVERRIDES = {}
LAST_CONTROLLER = None
DIAGONAL = np.array([1., 2., 1.])
SQRT_DIAGONAL = np.sqrt(DIAGONAL)


def method_settings(config, method="proposed"):
    """Describe the continuous learning law and its numerical realization."""
    result = legacy_method_settings(config, method)
    p = parameters_for_method(method)
    s = replace(SETTINGS, history=SETTINGS.history and p.historical_integration,
                residual_weighting=SETTINGS.residual_weighting and p.residual_weighting)
    result.update(implementation="TAES continuous projected minimax learning",
        parameters=asdict(replace(p, basis_scale=s.basis_scale, **OVERRIDES)),
        learning_settings=asdict(s),
        learning="bounded Isaacs residual on locally acquired data, re-evaluated at current weights",
        critic_update="W_dot=learning_rate*(H-metric projection of W-H^{-1}gradient minus W)",
        history="all retained acquisition-weighted samples" if s.history else "current sampled datum only",
        cost="tracking cost plus minimized quadratic input term and exact bounded adversarial value",
        integration="RK4 plant; adaptive projected RK4 critic with stagewise residual and metric reevaluation",
        integration_diagnostics="RK4 stages, projection optimality, flow descent and numerical projection corrections",
        initialization="0.05 of the original positive quadratic initializer, expressed in basis_scale=1",
        shared_method_values={k: result['shared_method_values'][k] for k in
            ('control_weight', 'critic_q_position', 'critic_q_velocity', 'discount_rate', 'game_gamma')},
        rank_diagnostic="instantaneous Jacobian Gram threshold only; no FE guarantee",
        inactive_legacy_parameters=['critic_gamma', 'critic_k1', 'critic_k2'])
    return result


def matrix_norm(weights):
    return float(np.linalg.norm(SQRT_DIAGONAL*weights))


def cone_value(weights):
    a, b, c = weights
    return .5*(a+c-np.hypot(a-c, 2*b))


def cone_jacobian(weights):
    a, b, c = weights
    radius = np.hypot(a-c, 2*b)
    if radius < 1e-15:
        return np.array([.5, 0., .5])
    return np.array([.5*(1-(a-c)/radius), -2*b/radius, .5*(1+(a-c)/radius)])


def project_weights(weights, radius):
    """Exact D-metric projection onto PSD, nonnegative cross term and a ball.

    D=diag(1,2,1) is the Frobenius matrix metric. Clamping a negative
    off-diagonal entry to zero, clipping eigenvalues, and radial scaling
    gives the projection for this two-by-two cone and its centered ball.
    """
    matrix = np.array([[weights[0], max(weights[1], 0.)],
                       [max(weights[1], 0.), weights[2]]])
    eig, vectors = np.linalg.eigh(matrix)
    matrix = (vectors*np.maximum(eig, 0.))@vectors.T
    result = np.array([max(matrix[0, 0], 0.), max(matrix[0, 1], 0.), max(matrix[1, 1], 0.)])
    return result*min(1., radius/max(matrix_norm(result), 1e-300))


def admissible(weights, radius, tolerance=1e-9):
    return (np.all(np.isfinite(weights)) and weights[1] >= 0.
            and cone_value(weights) >= -tolerance
            and matrix_norm(weights) <= radius+tolerance)


def residual_and_jacobian(weights, drift_rows, velocity_jacobians, costs,
                          control_weight, game_gamma, omega_bound):
    p = np.einsum("mbd,b->md", velocity_jacobians, weights)
    minimizing = -p/(2*control_weight)
    maximizing = p/(2*game_gamma**2)
    maximizing *= np.minimum(1., omega_bound/np.maximum(np.linalg.norm(maximizing, axis=1, keepdims=True), 1e-300))
    residual = (costs+drift_rows@weights-np.sum(p*p, axis=1)/(4*control_weight)
                +np.sum(p*maximizing, axis=1)-game_gamma**2*np.sum(maximizing**2, axis=1))
    jacobian = drift_rows+np.einsum("mbd,md->mb", velocity_jacobians, minimizing+maximizing)
    return residual, jacobian


def flow_direction(weights, hessian, gradient, settings):
    """H-metric projection defining the continuous vector field.

    The convex three-variable subproblem is solved numerically only when
    its unconstrained minimizer leaves the admissible weight set. A fixed
    point residual checks its first order optimality independently of the
    optimizer's success flag; no descent-direction fallback is substituted.
    """
    target = weights-np.linalg.solve(hessian, gradient)
    spectral = float(np.linalg.eigvalsh(hessian/SQRT_DIAGONAL[:, None]/SQRT_DIAGONAL[None, :])[-1])
    if admissible(target, settings.weight_radius, tolerance=0.):
        return target-weights, 0., 'interior'
    scale = max(1., float(np.linalg.norm(gradient)), float(np.linalg.norm(hessian)))

    def objective(y):
        d = y-weights
        return float(gradient@d+.5*d@hessian@d)/scale

    def derivative(y):
        return (gradient+hessian@(y-weights))/scale

    def optimality(y):
        qg = gradient+hessian@(y-weights)
        return matrix_norm(project_weights(y-qg/(spectral*DIAGONAL), settings.weight_radius)-y)

    options = dict(method='SLSQP', jac=derivative,
        bounds=[(0., settings.weight_radius)]*3,
        constraints=[{'type': 'ineq', 'fun': cone_value, 'jac': cone_jacobian},
            {'type': 'ineq', 'fun': lambda y: settings.weight_radius**2-np.dot(DIAGONAL*y, y),
             'jac': lambda y: -2*DIAGONAL*y}],
        options={'ftol': 1e-13, 'maxiter': 300})
    candidates = []
    for start in (weights, project_weights(target, settings.weight_radius)):
        solved = minimize(objective, start, **options)
        candidate = project_weights(solved.x, settings.weight_radius)
        defect = optimality(candidate)
        candidates.append((defect, objective(candidate), candidate))
        if defect <= settings.projection_tolerance*(1+matrix_norm(candidate)):
            return candidate-weights, defect, 'constrained'
    from .taes_weight_projection import boundary_projection
    candidate = project_weights(boundary_projection(weights, hessian, gradient, settings.weight_radius), settings.weight_radius)
    defect = optimality(candidate)
    if defect <= settings.projection_tolerance*(1+matrix_norm(candidate)):
        return candidate-weights, defect, 'active_faces'
    raise CriticIntegrationError('Weight metric projection did not meet its optimality tolerance',
        {'optimality_defect': defect, 'weights': weights.tolist(), 'candidate': candidate.tolist()})


class MinimaxReplayCritic(DynamicHistoryCritic):
    def __init__(self, config, weights, parameters, settings, omega_bound):
        super().__init__(config, weights, parameters)
        self.settings, self.omega_bound = settings, omega_bound
        if not admissible(weights, settings.weight_radius):
            raise ValueError("Initial critic weights are outside the admissible set")
        n = settings.maximum_samples
        self.drift_rows = np.zeros((n, 3))
        self.velocity_jacobians = np.zeros((n, 3, 3))
        self.costs, self.normalizers, self.data_weights = np.zeros(n), np.ones(n), np.zeros(n)
        self.count, self.next_sample = 0, 0.
        self.learning_start = (settings.minimum_samples-1)*settings.sample_period
        self.accepted_updates = self.rejected_updates = self.stationary_updates = 0
        self.update_trace = []
        self.last_diagnostics = {"accepted_steps": 0, "rejected_steps": 0,
                                 "minimum_accepted_step_s": 0.}

    def evaluate(self, weights):
        n = self.count
        r, j = residual_and_jacobian(weights, self.drift_rows[:n], self.velocity_jacobians[:n],
            self.costs[:n], self.config.control_weight, self.config.game_gamma, self.omega_bound)
        total = float(self.data_weights[:n].sum())
        if total <= 0:
            raise ValueError("Retained safety weights must have positive sum")
        return r/self.normalizers[:n], j/self.normalizers[:n, None], self.data_weights[:n]/total

    def vector_field(self, weights):
        r, j, sw = self.evaluate(weights)
        gram, gradient = j.T@(sw[:, None]*j), j.T@(sw*r)
        loss = .5*float(sw@(r*r))
        ridge = self.settings.regularization*max(float(np.trace(gram)), self.settings.regularization_floor)
        hessian = gram+ridge*np.eye(3)
        direction, defect, mode = flow_direction(weights, hessian, gradient, self.settings)
        return self.settings.learning_rate*direction, dict(gradient=gradient, hessian=hessian,
            gram=gram, loss=loss, direction=direction, optimality_defect=defect, mode=mode)

    def _rk4_trial(self, weights, duration):
        s = self.settings
        w = weights.copy()
        velocities, stage_weights, corrections = [], [], []
        maximum_projection, first = 0., None
        for stage in range(4):
            raw = w if stage == 0 else w+duration*(.5 if stage < 3 else 1.)*velocities[-1]
            y = raw if admissible(raw, s.weight_radius, tolerance=0.) else project_weights(raw, s.weight_radius)
            corrections.append((y-raw).tolist())
            maximum_projection = max(maximum_projection, matrix_norm(y-raw))
            velocity, info = self.vector_field(y)
            if first is None:
                first = info
            stage_weights.append(y.tolist())
            velocities.append(np.zeros(3) if s.frozen else velocity)
        raw = w+duration*(velocities[0]+2*velocities[1]+2*velocities[2]+velocities[3])/6
        after = raw if admissible(raw, s.weight_radius, tolerance=0.) else project_weights(raw, s.weight_radius)
        maximum_projection = max(maximum_projection, matrix_norm(after-raw))
        stage = dict(step_s=duration, weights=stage_weights,
            velocities=[v.tolist() for v in velocities], stage_projections=corrections,
            final_projection=(after-raw).tolist())
        return after, stage, first, maximum_projection

    def integrate(self, time, dt):
        """Adaptive RK4 with step doubling and a numerical feasibility check.

        The two-half-step solution is accepted only when both its difference
        from the coarse step and its feasibility projection corrections meet
        the weight error tolerance. Residuals and metric are recomputed at
        every stage. Stored data remain fixed during the physical interval.
        """
        s = self.settings
        before = self.weights.copy()
        elapsed, step = 0., min(dt, s.integration_step)
        stages, initial = [], None
        maximum_projection = maximum_error = 0.
        rejected, attempts = 0, 0
        while elapsed < dt-1e-14:
            step = min(step, dt-elapsed)
            coarse, _, info, _ = self._rk4_trial(self.weights, step)
            middle, first_stage, _, projection1 = self._rk4_trial(self.weights, step/2)
            fine, second_stage, _, projection2 = self._rk4_trial(middle, step/2)
            tolerance = s.integration_atol+s.integration_rtol*max(matrix_norm(self.weights), matrix_norm(fine))
            error = matrix_norm(fine-coarse)
            projection = max(projection1, projection2)
            attempts += 1
            if max(error, projection) > tolerance:
                rejected += 1
                step *= .5
                if step < 1e-10 or attempts > 10000:
                    raise CriticIntegrationError('Adaptive critic RK4 could not resolve the weight flow',
                        dict(time=time+elapsed, error=error, tolerance=tolerance))
                continue
            if initial is None:
                initial = info
            self.weights = fine
            stages.extend((first_stage, second_stage))
            maximum_projection = max(maximum_projection, projection)
            maximum_error = max(maximum_error, error/tolerance)
            elapsed += step
            if max(error, projection) < tolerance/32:
                step = min(2*step, s.integration_step)
        self.phi = initial['gram']
        self.psi = initial['gradient']-self.phi@before
        self.last_xi_norm = float(np.sqrt(2*initial['loss']))
        if np.linalg.eigvalsh(self.phi)[0] >= self.config.fe_threshold and not self.detected:
            self.detected, self.detection_time = True, float(time)
        self.last_update_norm = float(np.linalg.norm(self.weights-before))/dt
        self.last_substeps = len(stages)
        self.accepted_updates += 1
        self.rejected_updates += rejected
        entry = dict(time_s=float(time), duration_s=float(dt), weights_before=before.tolist(),
            weights_after=self.weights.tolist(), gradient=initial['gradient'].tolist(),
            hessian=initial['hessian'].tolist(), direction=initial['direction'].tolist(),
            loss_before=initial['loss'], projection_optimality=initial['optimality_defect'],
            projection_mode=initial['mode'], rk4_stages=stages,
            maximum_projection_correction=maximum_projection, maximum_scaled_error=maximum_error,
            retained_samples=self.count, accepted_steps=len(stages), rejected_steps=rejected,
            minimum_accepted_step_s=min(row['step_s'] for row in stages))
        self.last_diagnostics = entry
        self.update_trace.append(entry)

    def observe(self, time, dt, drift_row, velocity_jacobian, cost, varphi, normalizer):
        self.last_substeps = 0
        if dt <= 0:
            return
        if time >= self.next_sample-1e-9:
            if not self.settings.history:
                self.count = 0
            if self.count == len(self.costs):
                for name in ("drift_rows", "velocity_jacobians", "costs", "normalizers", "data_weights"):
                    array = getattr(self, name)
                    setattr(self, name, np.concatenate((array, np.zeros_like(array))))
            k = self.count
            self.drift_rows[k], self.velocity_jacobians[k] = drift_row, velocity_jacobian
            self.costs[k], self.normalizers[k] = cost, normalizer
            self.data_weights[k] = varphi if self.settings.residual_weighting else 1.
            self.count += 1
            self.next_sample += self.settings.sample_period
        minimum = self.settings.minimum_samples if self.settings.history else 1
        if self.count >= minimum and time >= self.learning_start-1e-9:
            self.integrate(time, dt)


class MinimaxTAESController(TAESController):
    def __init__(self, config, initial_weights, method="proposed", disturbance_scale=1.):
        global LAST_CONTROLLER
        old = parameters_for_method(method)
        if old.feedforward_basis:
            raise ValueError("This finalized critic uses the three quadratic features")
        self.experimental_settings = replace(SETTINGS,
            history=SETTINGS.history and old.historical_integration,
            residual_weighting=SETTINGS.residual_weighting and old.residual_weighting)
        s = self.experimental_settings
        initial = initial_weights*s.initial_scale*s.basis_scale/old.basis_scale
        super().__init__(config, initial, method, disturbance_scale)
        self.parameters = replace(old, basis_scale=s.basis_scale, **OVERRIDES)
        self.critics = [MinimaxReplayCritic(config, w, self.parameters, s, self.omega_bound) for w in initial]
        LAST_CONTROLLER = self

    def learn(self, time, dt, positions, velocities, reference_acceleration,
              applied_control, measured_acceleration, obstacles, active_obstacles):
        c, p = self.config, self.parameters
        drift = drag_acceleration(velocities, c.drag)
        disturbance = measured_acceleration-drift-applied_control
        if np.max(np.linalg.norm(disturbance, axis=1)) > self.omega_bound+1e-8:
            raise ValueError("Physical disturbance exceeds the safety bound")
        sigma, eta, phi = [], [], []
        for i, critic in enumerate(self.critics):
            z = self.z[i]
            values, jacobian, time_rate = self.basis_data[i]
            drift_row = (jacobian@np.r_[z[3:], drift[i]-reference_acceleration]+time_rate-c.discount_rate*values)/p.basis_scale
            velocity_jacobian = jacobian[:, 3:]/p.basis_scale
            cost = c.critic_q_position*float(z[:3]@z[:3])+c.critic_q_velocity*float(z[3:]@z[3:])
            r, j = residual_and_jacobian(critic.weights, drift_row[None], velocity_jacobian[None],
                np.array([cost]), c.control_weight, c.game_gamma, self.omega_bound)
            weight = self.residual_weight(i, time, positions, obstacles, active_obstacles)
            if not self.experimental_settings.residual_weighting:
                weight = 1.
            sigma.append(j[0])
            eta.append(float(r[0]-j[0]@critic.weights))
            phi.append(weight)
            was_detected = critic.detected
            critic.observe(time, dt, drift_row, velocity_jacobian, cost, weight, 1.+float(z@z))
            if critic.detected and not was_detected:
                self.fe_events.append({"agent": i+1, "time": critic.detection_time})
        self.last_data = {"sigma": np.asarray(sigma), "eta": np.asarray(eta),
            "varphi": np.asarray(phi), "physical_disturbance": disturbance}

    def metadata(self):
        result = {**method_settings(self.config, self.method),
                  "actual_initial_weights": self.initial_weights.tolist()}
        result.update(implementation="TAES local minimax replay and unchanged robust safety QPs",
            parameters=asdict(self.parameters), experimental_learning_settings=asdict(self.experimental_settings),
            learning="normalized bounded Isaacs residual; acquisition weights fixed; residual and Jacobian re-evaluated",
            critic_update="continuous H-metric projected flow integrated by RK4",
            history="all acquired local samples; no forgetting, recent channel, reset, or residual compensator",
            integration="RK4 plant; adaptive projected RK4 critic with stagewise residual and metric reevaluation",
            theory_status="continuous critic: integral stationarity bound with cumulative history variation; numerical trajectories are sampled",
            initialization="0.05 of existing positive quadratic initializer; no extra feedback branch",
            log_meaning="sigma/eta are a local nonlinear residual linearization; history_matrix is the current Jacobian Gram matrix",
            rank_diagnostic="instantaneous Gram threshold only; no persistent or finite excitation guarantee is asserted",
            critic_optimization=[{"samples": c.count, "accepted_updates": c.accepted_updates,
                "stationary_updates": c.stationary_updates, "rejected_updates": c.rejected_updates} for c in self.critics])
        return result
