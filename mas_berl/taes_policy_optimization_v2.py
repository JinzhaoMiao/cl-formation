"""Resolved RK4 evaluation and optional vanishing regression regularization."""
from dataclasses import asdict, dataclass, replace
import numpy as np

from .taes_policy_optimization import PolicyOptimizationSettings, PolicyOptimizationCritic, PolicyOptimizationController
from .taes_controller import TAESController
from .taes_critic import parameters_for_method


@dataclass(frozen=True)
class ResolvedPolicySettings(PolicyOptimizationSettings):
    integration_stability_factor: float = 2.
    ridge_decay_samples: float = 0.
    metric_matches_loss: bool = False

    def __post_init__(self):
        super().__post_init__()
        if not 0 < self.integration_stability_factor <= 2.5:
            raise ValueError('RK4 stability factor must be in (0, 2.5]')
        if self.ridge_decay_samples < 0 or not np.isfinite(self.ridge_decay_samples):
            raise ValueError('Nonnegative regularization decay scale required')
        if self.metric_matches_loss and self.evaluation_ridge <= 0:
            raise ValueError('The matching metric requires positive regression regularization')


SETTINGS = ResolvedPolicySettings()
OVERRIDES = {}
LAST_CONTROLLER = None


class ResolvedPolicyCritic(PolicyOptimizationCritic):
    def refresh_model(self):
        super().refresh_model()
        s = self.settings
        if s.ridge_decay_samples:
            self.loss_ridge /= (1+self.count/s.ridge_decay_samples)**2
        if s.metric_matches_loss:
            self.metric = self.phi+self.loss_ridge*np.eye(3)
        self.linear = np.linalg.solve(self.metric, self.phi+self.loss_ridge*np.eye(3))
        self.linear = .5*(self.linear+self.linear.T)
        self.constant = np.linalg.solve(self.metric, self.psi)

    def integrate(self, time, duration):
        # N(d)=d/sqrt(1+||d||^2) has derivative norm <=1. Resolving this
        # global stiffness bound prevents full/half RK4 steps from agreeing
        # at an unresolved nonlinear oscillation. This limits time, not W.
        settings = self.settings
        lipschitz = settings.learning_rate*float(np.linalg.norm(self.linear, 2))+settings.leakage
        maximum_step = min(settings.integration_step, settings.integration_stability_factor/lipschitz)
        self.settings = replace(settings, integration_step=maximum_step)
        try:
            super().integrate(time, duration)
            self.update_trace[-1].update(integration_lipschitz_bound=lipschitz, maximum_admissible_full_step_s=maximum_step)
        finally:
            self.settings = settings


class ResolvedPolicyController(PolicyOptimizationController):
    def __init__(self, config, initial_weights, method='proposed', disturbance_scale=1.):
        global LAST_CONTROLLER
        parameters = parameters_for_method(method)
        if parameters.feedforward_basis:
            raise ValueError('Keep the existing three quadratic features')
        self.experimental_settings = SETTINGS
        s = self.experimental_settings
        initial = initial_weights*s.initial_scale*s.basis_scale/parameters.basis_scale
        TAESController.__init__(self, config, initial, method, disturbance_scale)
        self.parameters = replace(parameters, basis_scale=s.basis_scale, **OVERRIDES)
        self.critics = [ResolvedPolicyCritic(config, w, self.parameters, s, self.omega_bound, config.drag[i])
            for i, w in enumerate(initial)]
        LAST_CONTROLLER = self

    def metadata(self):
        result = super().metadata()
        result.update(experimental_learning_settings=asdict(self.experimental_settings),
            numerical_stability='full RK4 step <=factor/(kappa*||M||+sigma), followed by step doubling; no change to physical RK4 grid',
            regression_regularization='ridge*max(trace(Phi),floor)/(1+sample_count/decay_samples)^2 if decay_samples>0',
            metric_follows_regularized_loss=self.experimental_settings.metric_matches_loss)
        return result


# The shared full-flight runner expects this class name on its learner module.
PolicyOptimizationController = ResolvedPolicyController
PolicyOptimizationSettings = ResolvedPolicySettings
