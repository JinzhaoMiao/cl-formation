"""Unprojected policy evaluation with the original executed CLF certificate.

The phase policy check retains the drag-sector certificate but does not order
the Lyapunov matrices across phases. Actual closed-loop tracking is certified
by the unchanged common CLF inequality in every feasible original safety QP.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import numpy as np

from .taes_policy_evaluation_pilot import (
    PolicyEvaluationSettings, PolicyEvaluationCritic, PolicyEvaluationController,
    policy_certificate)
from .taes_controller import TAESController
from .taes_critic import parameters_for_method


@dataclass(frozen=True)
class PolicyOptimizationSettings(PolicyEvaluationSettings):
    evaluation_ridge: float = 0.

    def __post_init__(self):
        super().__post_init__()
        if not np.isfinite(self.evaluation_ridge) or self.evaluation_ridge < 0:
            raise ValueError('Evaluation regularization must be finite and nonnegative')


SETTINGS = PolicyOptimizationSettings()
OVERRIDES = {}
LAST_CONTROLLER = None


class PolicyOptimizationCritic(PolicyEvaluationCritic):
    def refresh_model(self):
        super().refresh_model()
        self.loss_ridge = self.settings.evaluation_ridge*max(float(np.trace(self.phi)), self.settings.regularization_floor)
        self.linear = np.linalg.solve(self.metric, self.phi+self.loss_ridge*np.eye(3))
        self.linear = .5*(self.linear+self.linear.T)

    def loss(self, weights):
        return super().loss(weights)+.5*self.loss_ridge*float(weights@weights)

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
            event['reason'] = 'policy_sector_certificate_not_satisfied'
            for backtrack in range(s.policy_backtracks+1):
                fraction = s.policy_fraction*2.**(-backtrack)
                candidate = (1-fraction)*self.weights+fraction*self.evaluation_weights
                checked = policy_certificate(candidate, self.denominator, self.damping_bound)
                trial = dict(fraction=fraction, candidate=candidate.tolist(), certificate_exists=checked is not None)
                if checked is not None:
                    matrix, margin = checked
                    change = float(np.linalg.eigvalsh(matrix-self.certificate)[-1])
                    trial.update(decay_margin=margin, maximum_certificate_increase=change)
                    if margin >= s.certificate_decay:
                        self.weights = candidate
                        self.certificate, self.certificate_margin = matrix, margin
                        self.phase += 1
                        event.update(accepted=True, reason='policy_sector_certificate_satisfied', fraction=fraction,
                            certificate_after=matrix.tolist(), decay_margin=margin, maximum_certificate_increase=change)
                event['tested_fractions'].append(trial)
                if event['accepted']:
                    break
        event['actor_after'] = self.weights.tolist()
        self.policy_events.append(event)
        if event['accepted']:
            self.refresh_model()


class PolicyOptimizationController(PolicyEvaluationController):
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
        self.critics = [PolicyOptimizationCritic(config, w, self.parameters, s, self.omega_bound, config.drag[i])
            for i, w in enumerate(initial)]
        LAST_CONTROLLER = self

    def metadata(self):
        result = super().metadata()
        result.update(implementation='Unprojected regularized policy evaluation with the original executed CLF',
            experimental_learning_settings=asdict(self.experimental_settings),
            critic_update='W_dot=-kappa*N(H^{-1}((Phi+ridge*I)*W+Psi))-sigma*W; N(d)=d/sqrt(1+||d||^2)',
            policy_improvement='evaluation readiness and fixed-policy drag-sector check; no ordering of policy Lyapunov matrices',
            theory_status='weight boundedness; fixed-phase evaluation convergence; actual tracking and safety conditional on original common CLF/CBF QP feasibility',
            minimax_optimality_guarantee=False)
        return result
