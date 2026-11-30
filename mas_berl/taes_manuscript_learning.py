"""Selected unprojected learner and matched single module ablations."""
from dataclasses import asdict, dataclass, replace

from . import taes_policy_optimization_v2 as resolved

@dataclass(frozen=True)
class PolicyOptimizationSettings(resolved.ResolvedPolicySettings):
    residual_weighting: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.residual_weighting:
            raise ValueError('The manuscript learner uses uniform sample averaging')


SETTINGS = PolicyOptimizationSettings(initial_scale=.4, policy_period=.2)
OVERRIDES = dict(residual_weighting=False, projection_direction_weight=16.)
LAST_CONTROLLER = None


class ManuscriptCritic(resolved.ResolvedPolicyCritic):
    def observe(self, time, dt, drift_row, velocity_jacobian, cost, varphi, normalizer):
        settings = self.settings
        if settings.frozen:
            raise ValueError('The declared manuscript ablations do not freeze learning')
        if not settings.history:
            if dt > 0 and time >= self.next_sample-1e-9:
                self.count = 0
            # Retain one sample but keep the common 0.4 s warmup and the full
            # information gate for policy changes. The evaluator still runs.
            self.settings = replace(settings, minimum_samples=1)
        try:
            super().observe(time, dt, drift_row, velocity_jacobian, cost, varphi, normalizer)
        finally:
            self.settings = settings


class PolicyOptimizationController(resolved.ResolvedPolicyController):
    def __init__(self, config, initial_weights, method='proposed', disturbance_scale=1.):
        global LAST_CONTROLLER
        if SETTINGS.residual_weighting or OVERRIDES.get('residual_weighting', False):
            raise ValueError('The manuscript learner uses uniform sample averaging')
        resolved.SETTINGS = SETTINGS
        resolved.OVERRIDES = dict(OVERRIDES, residual_weighting=False)
        super().__init__(config, initial_weights, method, disturbance_scale)
        self.critics = [ManuscriptCritic(config, critic.weights.copy(), self.parameters,
            self.experimental_settings, self.omega_bound, config.drag[i])
            for i, critic in enumerate(self.critics)]
        LAST_CONTROLLER = self

    def metadata(self):
        result = super().metadata()
        result.update(implementation='Manuscript unprojected policy evaluation and relaxed policy updates',
            experimental_learning_settings=asdict(self.experimental_settings),
            initialization='0.4 times the existing analytic initializer; W(0)=hat W(0)=0.8*[s11,s12,s22]',
            history=('all locally acquired samples contribute equally' if self.experimental_settings.history
                     else 'latest acquired sample; common 0.4 s warmup; unchanged full information gate'),
            critic_update='W_dot=-kappa*N(Lambda^{-1}(Phi*W+Psi))-sigma*W; no loss ridge in the selected method',
            forgetting='none; retained samples contribute equally',
            legacy_acquisition_weight_diagnostic='taes_varphi is identically one for output compatibility',
            weight_constraints=None, weight_projection=False)
        for name in ('residual_varpi', 'residual_power'):
            result['parameters'].pop(name, None)
        return result
