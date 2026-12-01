"""Concurrent evaluation and obstacle prediction for policy updates."""
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import numpy as np
from . import prediction_kernel

from .taes_manuscript_learning import ManuscriptCritic, PolicyOptimizationSettings as LearningSettings
from .taes_controller import TAESController
from .taes_critic import ControllerFailure, parameters_for_method
from .taes_minimax import MinimaxTAESController
from .taes_qp import project_exact
from .benchmark_scenario import long_course_reference_kinematics


@dataclass(frozen=True)
class PolicyOptimizationSettings(LearningSettings):
    uses_policy_certificate = False
    initial_scale: float = .4
    policy_period: float = .2
    policy_backtracks: int = 0  # Inherited compatibility field; never used.
    prediction_gain: float = 10.
    prediction_horizon: float = 1.2
    prediction_step: float = .04
    prediction_hold_time: float = .2
    difference_step: float = .08
    collision_loss_weight: float = 4.
    obstacle_motion_prediction: bool = True

    def __post_init__(self):
        super().__post_init__()
        if not np.isfinite(self.prediction_gain) or self.prediction_gain < 0:
            raise ValueError('Nonnegative finite prediction gain required')
        for name in ('prediction_horizon', 'prediction_step', 'prediction_hold_time',
                     'difference_step', 'collision_loss_weight'):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(name)
        if self.prediction_horizon <= self.prediction_hold_time:
            raise ValueError('Prediction horizon must exceed the initial holding time')
        for duration in (self.prediction_horizon, self.prediction_hold_time):
            if abs(duration/self.prediction_step-round(duration/self.prediction_step)) > 1e-8:
                raise ValueError('Prediction intervals must contain whole RK4 steps')
        if (self.policy_backtracks or not self.history or self.frozen or self.residual_weighting
                or self.evaluation_ridge or self.ridge_decay_samples or self.metric_matches_loss):
            raise ValueError('Use only the current manuscript learning law')

    def prediction_parameters(self):
        return dict(prediction_gain=self.prediction_gain, prediction_step_s=self.prediction_step,
                    prediction_horizon_s=self.prediction_horizon, prediction_hold_time_s=self.prediction_hold_time,
                    policy_period_s=self.policy_period, obstacle_motion_prediction=self.obstacle_motion_prediction,
                    difference_step=self.difference_step, collision_loss_weight=self.collision_loss_weight)


SETTINGS = PolicyOptimizationSettings()
OVERRIDES = dict(residual_weighting=False, projection_direction_weight=16.)


@lru_cache(maxsize=2048)
def prescribed_reference(time):
    return long_course_reference_kinematics(time)


def reference(context, elapsed, trajectory=prescribed_reference):
    p, v, _ = trajectory(context['time_s']+elapsed)
    return p+np.asarray(context['formation_offset']), v


def candidate_policy(state, weights, context, elapsed, reference_at=reference):
    position, velocity = reference_at(context, elapsed)
    ep, ev = state[:, :3]-position, state[:, 3:6]-velocity
    return -(weights[:, 1, None]*ep+weights[:, 2, None]*ev)/(
        2*context['control_weight']*context['basis_scale'])


def predicted_center(obj, elapsed):
    return np.asarray(obj['center'])+elapsed*np.asarray(obj['velocity'])


def finite_weight_loss(context, weights, settings, config, reference_at=reference):
    """RK4 of the declared prediction and its discounted S_i integral.

    State columns 6:9 integrate tracking, control, and overlap costs. There is
    no terminal/intervention cost and no normalization of S_i. After the first
    held current QP input, candidate feedback is evaluated at every RK4 stage
    and clipped to the prescribed fixed forecast box, without future QPs.
    """
    weights = np.asarray(weights, float).reshape(-1, 3)
    state = np.tile(np.r_[context['x'], context['velocity'], 0., 0., 0.], (len(weights), 1))
    raw = candidate_policy(state, weights, context, 0., reference_at)
    A = np.asarray(context['A'], float).reshape(-1, 3)
    b, lower, upper, metric = (np.asarray(context[k], float) for k in ('b', 'lower', 'upper', 'metric'))
    first = np.empty_like(raw)
    iterations = 0
    for index, target in enumerate(raw):
        action, steps = project_exact(target, A, b, lower, upper, metric, config)
        if action is None:
            raise ControllerFailure('Current QP failed while evaluating policy weights',
                dict(failure_phase='prediction_current_qp', context=context,
                     candidate_weights=weights[index].tolist(), failure_action='stop_and_record'))
        first[index] = action
        iterations += steps
    centers = np.asarray([obj['center'] for obj in context['objects']], float).reshape(-1, 3)
    velocities = np.asarray([obj['velocity'] for obj in context['objects']], float).reshape(-1, 3)
    radii = np.asarray([obj['radius'] for obj in context['objects']], float)
    if not settings.obstacle_motion_prediction:
        velocities = np.zeros_like(velocities)

    with np.errstate(over='raise', invalid='raise', divide='raise'):
        try:
            prediction_kernel.integrate(state, weights, first, centers, velocities, radii,
                                        context, settings, reference_at)
        except FloatingPointError as exc:
            raise ControllerFailure('Nonfinite predicted state or cost',
                dict(failure_phase='prediction_integration', context=context, failure_action='stop_and_record')) from exc
    tracking, energy, collision = state[:, 6], state[:, 7], state[:, 8]
    score = tracking+energy+settings.collision_loss_weight*collision
    if not np.isfinite(state).all() or not np.isfinite(score).all():
        raise ControllerFailure('Nonfinite prediction evaluation', dict(failure_phase='prediction_evaluation'))
    return dict(score=score, tracking=tracking, energy=energy, collision=collision,
        first_actions=first, final_state=state[:, :6], qp_iterations=iterations)


def prediction_direction(context, weights, settings, config, reference_at=reference):
    if settings.prediction_gain == 0 or not context['objects']:
        return np.zeros(3), None
    weights = np.asarray(weights)
    offsets = settings.difference_step * np.eye(3)
    probes = np.vstack((weights + offsets, weights - offsets))
    costs = finite_weight_loss(context, probes, settings, config, reference_at)
    scores = costs['score']
    gradient = (scores[:3] - scores[3:]) / (2 * settings.difference_step)
    return gradient, dict(context=context, probe_weights=probes.tolist(),
        costs={key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in costs.items()},
        gradient=gradient.tolist(), normalized_direction=(gradient/np.hypot(1., np.linalg.norm(gradient))).tolist())


class CurrentTheoryCritic(ManuscriptCritic):
    def __init__(self, config, weights, parameters, settings, omega_bound, drag, reference_at=reference):
        super().__init__(config, weights, parameters, settings, omega_bound, drag, certify_initial_policy=False)
        self.last_diagnostics['minimum_accepted_step_s'] = 0.
        self.prediction_context = None
        self.reference_at = reference_at

    def review_policy(self, time):
        s = self.settings
        direction = self.linear@self.evaluation_weights+self.constant
        readiness = float(np.linalg.norm(direction)/(1+np.linalg.norm(self.evaluation_weights)))
        minimum_information = float(np.linalg.eigvalsh(self.phi)[0])
        event = dict(time_s=float(time), phase=self.phase, actor_before=self.weights.tolist(),
            critic=self.evaluation_weights.tolist(), evaluation_ratio=readiness,
            minimum_information=minimum_information, accepted=False, prediction=None)
        if readiness <= s.evaluation_tolerance and minimum_information >= s.information_tolerance:
            if self.prediction_context is None:
                raise RuntimeError('Current local data missing at policy update')
            gradient, detail = prediction_direction(self.prediction_context, self.weights, s, self.config, self.reference_at)
            normalized = gradient/np.hypot(1., np.linalg.norm(gradient))
            self.weights = ((1-s.policy_fraction)*self.weights+s.policy_fraction*self.evaluation_weights
                -s.policy_fraction*s.prediction_gain*normalized)
            self.phase += 1
            event.update(accepted=True, reason='declared_evaluation_and_information_conditions',
                fraction=s.policy_fraction, prediction=detail,
                prediction_update_term=(-s.policy_fraction*s.prediction_gain*normalized).tolist())
        else:
            event['reason'] = 'evaluation_or_information_not_ready'
        event['actor_after'] = self.weights.tolist()
        self.policy_events.append(event)
        if event['accepted']:
            self.refresh_model()


class PolicyOptimizationController(TAESController):
    learn = MinimaxTAESController.learn

    def __init__(self, config, initial_weights, method='proposed', disturbance_scale=1., *,
                 settings=SETTINGS, overrides=None, reference_at=reference):
        if method != 'proposed':
            raise ValueError('This entry point runs only the proposed method')
        parameters = parameters_for_method(method)
        self.experimental_settings = settings
        initial = initial_weights*settings.initial_scale*settings.basis_scale/parameters.basis_scale
        super().__init__(config, initial, method, disturbance_scale)
        self.parameters = replace(parameters, basis_scale=settings.basis_scale, **(OVERRIDES if overrides is None else overrides))
        self.critics = [CurrentTheoryCritic(config, w, self.parameters, settings, self.omega_bound, config.drag[i], reference_at)
            for i, w in enumerate(initial)]

    def prepare_control_problem(self, time, dt, positions, velocities, reference_position,
            reference_velocity, obstacles, active_obstacles, previous_control, **kwargs):
        result = super().prepare_control_problem(time, dt, positions, velocities, reference_position,
            reference_velocity, obstacles, active_obstacles, previous_control, **kwargs)
        _, lower, upper, _, _ = result
        c, p = self.config, self.parameters
        for i, critic in enumerate(self.critics):
            objects = []
            for l in sorted(active_obstacles[i]):
                center, velocity, _ = obstacles[l].kinematics(time)
                objects.append(dict(identifier=l, center=center.tolist(), velocity=velocity.tolist(),
                    radius=c.agent_radius+obstacles[l].radius))
            critic.prediction_context = dict(time_s=float(time), agent=i,
                x=positions[i].tolist(), velocity=velocities[i].tolist(),
                formation_offset=c.formation_offsets[i].tolist(),
                A=self.last_rows[i].tolist(), b=self.last_rhs[i].tolist(),
                lower=lower[i].tolist(), upper=upper[i].tolist(), metric=self.projection_metric.tolist(),
                objects=objects, drag=float(c.drag[i]), control_weight=c.control_weight,
                position_weight=c.critic_q_position, velocity_weight=c.critic_q_velocity,
                basis_scale=p.basis_scale, input_limit=c.input_limit, discount_rate=c.discount_rate)
        return result

    def metadata(self):
        return dict(implementation='Current manuscript concurrent evaluation with prediction in the original policy weights',
            method=self.method, parameters=asdict(self.parameters),
            experimental_learning_settings=asdict(self.experimental_settings),
            actual_initial_weights=self.initial_weights.tolist(),
            initialization='W(0)=hat W(0)=0.8*[s11,s12,s22]',
            critic_update='W_dot=-kappa*N(Lambda^{-1}(Phi*W+Psi))-sigma*W',
            history='all local samples, uniformly averaged and reevaluated using current policy weights; no resets or forgetting',
            policy_improvement='two declared gates, then fixed relaxation and normalized prediction direction',
            prediction_loss='discounted integral of S_i at omega=0, plus unweighted-in-time physical overlap integral',
            prediction_reference='unchanged prescribed analytic reference evaluated on the forecast interval',
            prediction_input=(f'current QP action held for {self.experimental_settings.prediction_hold_time:g} s, '
                              f'then learned feedback clipped to fixed box [-{self.config.input_limit:g},{self.config.input_limit:g}]^3'),
            prediction='constant velocity using only current locally detected obstacle position and velocity',
            empty_obstacle_set='zero prediction direction',
            additional_learned_weights=False, weight_projection=False, weight_clipping=False,
            policy_certificate_gate=False, policy_backtracking=False, controller_fallback=False,
            future_hard_constraints=False, future_candidate_rejection=False, physical_disturbance_predictor=False,
            safety_solver='unchanged distributed current QP, including original actuator and rate constraints',
            directional_metric_coefficient=self.config.control_weight*self.parameters.projection_direction_weight,
            integration='RK4 physical state; RK4 forecast and integrals; resolved adaptive RK4 evaluation weights',
            log_meaning=('timeseries.npz stores policy weights in taes_weights_after_update, evaluation weights in '
                         'evaluation_weights_after_update, and per-cycle counts for each agent in policy_accept_count '
                         'and prediction_evaluation_count'),
            unused_inherited_settings=['certificate_decay', 'reference_speed_bound'],
            failure_action='stop and retain partial data; no replacement controller')
