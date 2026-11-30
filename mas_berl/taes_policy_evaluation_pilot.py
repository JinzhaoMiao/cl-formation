"""Separate unconstrained policy evaluation from certified policy changes.

The evaluation weights have no projection, clipping, sign or norm constraint.
The deployed policy is held during each evaluation phase. A policy change is
accepted only after evaluation and a quadratic stability certificate check.
The original plant, safety QPs, actuator limits and local data acquisition stay.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import numpy as np

from .taes_controller import TAESController
from .taes_critic import DynamicHistoryCritic, CriticIntegrationError, parameters_for_method, method_settings
from .taes_minimax import MinimaxTAESController


@dataclass(frozen=True)
class PolicyEvaluationSettings:
    uses_policy_certificate = True
    initial_scale: float = .05
    basis_scale: float = 1.
    sample_period: float = .2
    maximum_samples: int = 2000
    minimum_samples: int = 3
    learning_rate: float = 500.
    leakage: float = .001
    regularization: float = 1e-4
    regularization_floor: float = 1e-3
    integration_step: float = .02
    integration_rtol: float = 1e-5
    integration_atol: float = 1e-8
    policy_period: float = 1.
    policy_fraction: float = .1
    policy_backtracks: int = 10
    evaluation_tolerance: float = .02
    information_tolerance: float = 1e-12
    certificate_decay: float = .05
    reference_speed_bound: float = 2.
    history: bool = True
    residual_weighting: bool = True
    frozen: bool = False

    def __post_init__(self):
        positive = ('initial_scale', 'basis_scale', 'sample_period', 'learning_rate', 'leakage',
                    'regularization', 'regularization_floor', 'integration_step', 'integration_rtol',
                    'integration_atol', 'policy_period', 'evaluation_tolerance', 'information_tolerance')
        if self.uses_policy_certificate:
            positive += ('certificate_decay', 'reference_speed_bound')
        for name in positive:
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be finite and positive')
        if not 0 < self.policy_fraction <= 1 or self.policy_backtracks < 0:
            raise ValueError('Invalid policy improvement parameters')


SETTINGS = PolicyEvaluationSettings()
OVERRIDES = {}
LAST_CONTROLLER = None


def affine_policy_data(actor, drift, jacobian, cost, normalizer, input_cost, gamma, omega_bound):
    """Coefficients fixed in evaluation W for fixed controller/adversary policies.

    jacobian has shape (samples, features, velocity dimension). The minimax
    policies are evaluated at the phase's actor, not at the evaluation weights.
    """
    p = np.einsum('nij,i->nj', jacobian, actor)
    control = -p/(2*input_cost)
    disturbance = p/(2*gamma**2)
    disturbance *= np.minimum(1., omega_bound/np.maximum(np.linalg.norm(disturbance, axis=1, keepdims=True), 1e-15))
    rows = (drift+np.einsum('nij,nj->ni', jacobian, control+disturbance))/normalizer[:, None]
    offset = (cost+input_cost*np.sum(control*control, axis=1)-gamma**2*np.sum(disturbance*disturbance, axis=1))/normalizer
    return rows, offset


def policy_certificate(actor, denominator, damping_bound):
    """Analytic 2x2 certificate for the current isotropic second-order policy.

    Solves A(0).T P+P A(0)=-I, then checks the drag-sector endpoints.
    This is a controller certificate, not a projection of either weight vector.
    """
    kp, kv = float(actor[1]/denominator), float(actor[2]/denominator)
    if kp <= 0 or kv <= 0:
        return None
    cross = 1/(2*kp)
    speed = (1+2*cross)/(2*kv)
    matrix = np.array([[kv*cross+kp*speed, cross], [cross, speed]])
    if not np.all(np.isfinite(matrix)) or np.linalg.eigvalsh(matrix)[0] <= 0:
        return None
    margins = []
    for damping in (0., damping_bound):
        dynamics = np.array([[0., 1.], [-kp, -kv-damping]])
        margins.append(float(np.linalg.eigvalsh(-(dynamics.T@matrix+matrix@dynamics))[0]))
    return matrix, min(margins)


class PolicyEvaluationCritic(DynamicHistoryCritic):
    def __init__(self, config, weights, parameters, settings, omega_bound, drag, *, certify_initial_policy=True):
        super().__init__(config, weights, parameters)
        self.settings, self.omega_bound = settings, omega_bound
        if np.shape(weights) != (3,) or not np.all(np.isfinite(weights)):
            raise ValueError('Three finite initial actor parameters required')
        self.evaluation_weights = np.asarray(weights, dtype=float).copy()
        if certify_initial_policy:
            self.denominator = 2*config.control_weight*settings.basis_scale
            self.speed_bound = max(settings.reference_speed_bound,
                np.sqrt((np.sqrt(3)*config.input_limit+omega_bound)/drag))
            self.damping_bound = 2*drag*self.speed_bound
            certificate = policy_certificate(self.weights, self.denominator, self.damping_bound)
            if certificate is None or certificate[1] < settings.certificate_decay:
                raise ValueError('The original initial policy fails the stability certificate')
            self.certificate = certificate[0]
            self.certificate_margin = certificate[1]
        n = settings.maximum_samples
        self.drift_rows, self.velocity_jacobians = np.zeros((n, 3)), np.zeros((n, 3, 3))
        self.costs, self.normalizers, self.data_weights = np.zeros(n), np.ones(n), np.zeros(n)
        self.count, self.next_sample = 0, 0.
        self.learning_start = (settings.minimum_samples-1)*settings.sample_period
        self.next_policy = self.learning_start+settings.policy_period
        self.phase = 0
        self.accepted_updates = self.rejected_updates = self.stationary_updates = 0
        self.update_trace, self.policy_events = [], []
        self.last_diagnostics = {'accepted_steps': 0, 'rejected_steps': 0, 'minimum_accepted_step_s': 0.}

    def refresh_model(self):
        n = self.count
        self.rows, self.offset = affine_policy_data(self.weights, self.drift_rows[:n], self.velocity_jacobians[:n],
            self.costs[:n], self.normalizers[:n], self.config.control_weight, self.config.game_gamma, self.omega_bound)
        if self.settings.residual_weighting:
            acquisition = self.data_weights[:n]
            self.sample_weights = acquisition/acquisition.sum()
        else:
            self.sample_weights = np.full(n, 1./n)
        self.phi = self.rows.T@(self.sample_weights[:, None]*self.rows)
        self.psi = self.rows.T@(self.sample_weights*self.offset)
        ridge = self.settings.regularization*max(float(np.trace(self.phi)), self.settings.regularization_floor)
        self.metric = self.phi+ridge*np.eye(3)
        self.linear = np.linalg.solve(self.metric, self.phi)
        self.linear = .5*(self.linear+self.linear.T)
        self.constant = np.linalg.solve(self.metric, self.psi)

    def vector_field(self, weights):
        direction = self.linear@weights+self.constant
        normalized = direction/np.hypot(1., np.linalg.norm(direction))
        velocity = -self.settings.learning_rate*normalized-self.settings.leakage*weights
        if not np.all(np.isfinite(velocity)):
            raise CriticIntegrationError('Nonfinite policy evaluation flow', dict(weights=weights.tolist()))
        return velocity

    def loss(self, weights):
        residual = self.rows@weights+self.offset
        return .5*float(self.sample_weights@(residual*residual))

    def rk4(self, weights, duration):
        k1 = self.vector_field(weights)
        k2 = self.vector_field(weights+duration*k1/2)
        k3 = self.vector_field(weights+duration*k2/2)
        k4 = self.vector_field(weights+duration*k3)
        return weights+duration*(k1+2*k2+2*k3+k4)/6

    def integrate(self, time, duration):
        before = self.evaluation_weights.copy()
        s = self.settings
        entry = dict(time_s=float(time), duration_s=float(duration), phase=self.phase,
            actor_before=self.weights.tolist(), critic_before=before.tolist(),
            phi=self.phi.tolist(), psi=self.psi.tolist(), metric=self.metric.tolist(),
            derivative_before=self.vector_field(before).tolist(), loss_before=self.loss(before), retained_samples=self.count)
        elapsed, step, rejected, accepted = 0., min(duration, s.integration_step), 0, 0
        minimum_step, maximum_error = np.inf, 0.
        while elapsed < duration-1e-14:
            step = min(step, duration-elapsed)
            full = self.rk4(self.evaluation_weights, step)
            middle = self.rk4(self.evaluation_weights, step/2)
            fine = self.rk4(middle, step/2)
            tolerance = s.integration_atol+s.integration_rtol*max(np.linalg.norm(self.evaluation_weights), np.linalg.norm(fine))
            error = float(np.linalg.norm(fine-full))
            if error > tolerance:
                rejected += 1
                step *= .5
                if step < 1e-10 or rejected > 10000:
                    raise CriticIntegrationError('Unconstrained policy evaluation RK4 failed to meet tolerance',
                        dict(time=time+elapsed, error=error, tolerance=tolerance))
                continue
            self.evaluation_weights = fine
            elapsed += step
            accepted += 2
            minimum_step = min(minimum_step, step/2)
            maximum_error = max(maximum_error, error/tolerance)
            if error < tolerance/32:
                step = min(2*step, s.integration_step)
        entry.update(critic_after=self.evaluation_weights.tolist(), loss_after=self.loss(self.evaluation_weights),
            accepted_steps=accepted, rejected_steps=rejected, minimum_accepted_step_s=minimum_step,
            maximum_scaled_error=maximum_error)
        self.last_substeps = accepted
        self.last_update_norm = float(np.linalg.norm(self.evaluation_weights-before))/duration
        self.last_xi_norm = float(np.sqrt(max(0., 2*entry['loss_after'])))
        self.accepted_updates += 1
        self.rejected_updates += rejected
        self.last_diagnostics = entry
        self.update_trace.append(entry)

    def review_policy(self, time):
        s = self.settings
        direction = self.linear@self.evaluation_weights+self.constant
        readiness = float(np.linalg.norm(direction)/(1+np.linalg.norm(self.evaluation_weights)))
        minimum_information = float(np.linalg.eigvalsh(self.phi)[0])
        event = dict(time_s=float(time), phase=self.phase, actor_before=self.weights.tolist(),
            critic=self.evaluation_weights.tolist(), evaluation_ratio=readiness,
            minimum_information=minimum_information, certificate_before=self.certificate.tolist(),
            accepted=False, tested_fractions=[])
        if readiness > s.evaluation_tolerance or minimum_information < s.information_tolerance:
            event['reason'] = 'evaluation_not_ready'
        else:
            event['reason'] = 'stability_certificate_not_satisfied'
            for backtrack in range(s.policy_backtracks+1):
                fraction = s.policy_fraction*2.**(-backtrack)
                candidate = (1-fraction)*self.weights+fraction*self.evaluation_weights
                checked = policy_certificate(candidate, self.denominator, self.damping_bound)
                trial = dict(fraction=fraction, candidate=candidate.tolist(), certificate_exists=checked is not None)
                if checked is not None:
                    matrix, margin = checked
                    change = float(np.linalg.eigvalsh(matrix-self.certificate)[-1])
                    trial.update(decay_margin=margin, maximum_certificate_increase=change)
                    if margin >= s.certificate_decay and change <= 0.:
                        self.weights = candidate
                        self.certificate, self.certificate_margin = matrix, margin
                        self.phase += 1
                        event.update(accepted=True, reason='certificate_satisfied', fraction=fraction,
                            certificate_after=matrix.tolist(), decay_margin=margin, maximum_certificate_increase=change)
                event['tested_fractions'].append(trial)
                if event['accepted']:
                    break
        event['actor_after'] = self.weights.tolist()
        self.policy_events.append(event)
        if event['accepted']:
            self.refresh_model()

    def observe(self, time, dt, drift_row, velocity_jacobian, cost, varphi, normalizer):
        self.last_substeps = 0
        if dt <= 0:
            return
        if time >= self.next_sample-1e-9:
            if self.count == len(self.costs):
                for name in ('drift_rows', 'velocity_jacobians', 'costs', 'normalizers', 'data_weights'):
                    array = getattr(self, name)
                    setattr(self, name, np.concatenate((array, np.zeros_like(array))))
            k = self.count
            self.drift_rows[k], self.velocity_jacobians[k] = drift_row, velocity_jacobian
            self.costs[k], self.normalizers[k] = cost, normalizer
            self.data_weights[k] = varphi if self.settings.residual_weighting else 1.
            self.count += 1
            self.next_sample += self.settings.sample_period
            self.refresh_model()
        if self.count >= self.settings.minimum_samples and time >= self.learning_start-1e-9:
            self.integrate(time, dt)
            if time+dt >= self.next_policy-1e-9:
                self.review_policy(time+dt)
                self.next_policy += self.settings.policy_period
            self.update_trace[-1]['actor_after'] = self.weights.tolist()
            if np.linalg.eigvalsh(self.phi)[0] >= self.config.fe_threshold and not self.detected:
                self.detected, self.detection_time = True, float(time)


class PolicyEvaluationController(TAESController):
    learn = MinimaxTAESController.learn

    def __init__(self, config, initial_weights, method='proposed', disturbance_scale=1.):
        global LAST_CONTROLLER
        parameters = parameters_for_method(method)
        if parameters.feedforward_basis:
            raise ValueError('This study retains the existing three quadratic features')
        self.experimental_settings = SETTINGS
        s = self.experimental_settings
        initial = initial_weights*s.initial_scale*s.basis_scale/parameters.basis_scale
        super().__init__(config, initial, method, disturbance_scale)
        self.parameters = replace(parameters, basis_scale=s.basis_scale, **OVERRIDES)
        self.critics = [PolicyEvaluationCritic(config, w, self.parameters, s, self.omega_bound, config.drag[i])
            for i, w in enumerate(initial)]
        LAST_CONTROLLER = self

    def control(self, time, dt, positions, velocities, reference_position, reference_velocity, *args, **kwargs):
        if np.linalg.norm(reference_velocity) > self.experimental_settings.reference_speed_bound+1e-9:
            raise ValueError('Reference speed exceeds the analytical certificate domain')
        for agent, critic in enumerate(self.critics):
            if np.linalg.norm(velocities[agent]) > critic.speed_bound+1e-6:
                raise ValueError('Physical speed exceeds the analytical certificate domain')
        return super().control(time, dt, positions, velocities, reference_position, reference_velocity, *args, **kwargs)

    def metadata(self):
        result = method_settings(self.config, self.method)
        result.update(implementation='Unconstrained policy evaluation with certified policy changes',
            parameters=asdict(self.parameters), experimental_learning_settings=asdict(self.experimental_settings),
            actual_initial_weights=self.initial_weights.tolist(),
            critic_update='W_dot=-kappa*(H^{-1}(Phi*W+Psi))/sqrt(1+||H^{-1}(Phi*W+Psi)||^2)-sigma*W',
            evaluation='affine residual for frozen control and bounded adversarial policies; all historical states reevaluated at each phase',
            history='all locally acquired samples and their fixed acquisition weights',
            policy_improvement='relaxed value-gradient improvement after evaluation readiness and nonincreasing quadratic certificate checks',
            integration='RK4 plant and adaptive RK4 evaluation weights; no weight projections or clipping',
            weight_constraints=None, initialization='same weak positive initializer as the preceding projected method',
            log_meaning=('critic_weights and taes_weights_after_update contain deployed policy weights. '
                         'Each critic keeps its evaluation_weights and policy_events in memory.'),
            theory_status='separate feasibility study; closed-loop safety remains conditional on original QP feasibility',
            policy_certificate=[dict(damping_bound=c.damping_bound, speed_bound=c.speed_bound,
                accepted=sum(event['accepted'] for event in c.policy_events), reviews=len(c.policy_events)) for c in self.critics])
        return result
