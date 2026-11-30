"""Install the recorded learning settings for one closed-loop case."""
import json
from pathlib import Path
from time import perf_counter_ns
from dataclasses import replace
from functools import lru_cache, partial
import numpy as np
from . import taes_current_theory as learner
from .benchmark_scenario import long_course_reference_kinematics


def timed_call(function, samples):
    def measured(*args, **kwargs):
        start = perf_counter_ns()
        result = function(*args, **kwargs)
        samples.append((perf_counter_ns() - start) * 1e-9)
        return result
    return measured


class ReviewLearningSettings(learner.PolicyOptimizationSettings):
    """Allow the declared history ablation without relaxing other model guards."""

    def __post_init__(self):
        if not self.history:
            # Validate every other setting through the unchanged full-method
            # validator. The inherited latest-sample implementation is reused.
            replace(self, history=True)
        else:
            super().__post_init__()


def learning_options(method, parameters=None):
    if parameters is None:
        path = Path(__file__).resolve().parents[1] / 'config' / 'learning.json'
        parameters = json.loads(path.read_text(encoding='utf-8'))[method]
    return ReviewLearningSettings(**parameters['learning_settings']), parameters['controller_overrides']


class ReviewController(learner.PolicyOptimizationController):
    def __init__(self, config, weights, method, disturbance_scale, *, case=None,
                 reference_function=long_course_reference_kinematics, review_log=None, timing=None, options=None):
        learner.prediction_kernel.require_kernel()
        settings, overrides = options if options is not None else learning_options((case or {}).get('method', 'full'))
        reference_at = partial(learner.reference, trajectory=lru_cache(maxsize=2048)(reference_function))
        super().__init__(config, weights, method, disturbance_scale, settings=settings,
                         overrides=overrides, reference_at=reference_at)
        self.case = dict(case or {})
        self.review_learning = [] if review_log is None else review_log
        self.learn_step = super().learn
        if timing is not None:
            self.control = timed_call(self.control, timing[0])
            self.learn_step = timed_call(self.learn_step, timing[1])

    def learn(self, time, dt, *args, **kwargs):
        before = [len(critic.policy_events) for critic in self.critics]
        # Logging only: retain W separately from the deployed policy hat W.
        try:
            self.learn_step(time, dt, *args, **kwargs)
        finally:
            # An earlier agent may have completed a review when a later agent fails.
            checks, accepted, predictions = [], [], []
            for critic, start in zip(self.critics, before):
                events = critic.policy_events[start:]
                for event in events:
                    event['retained_samples'] = critic.count
                    event['control_time_s'] = float(time)
                checks.append(len(events))
                accepted.append(sum(event['accepted'] for event in events))
                predictions.append(sum(event['prediction'] is not None for event in events))
        self.review_learning.append(dict(time_s=float(time), end_time_s=float(time+dt),
            evaluation_weights=np.array([critic.evaluation_weights for critic in self.critics]),
            retained_samples=[critic.count for critic in self.critics],
            policy_checks=checks, accepted_updates=accepted, prediction_evaluations=predictions))

    def metadata(self):
        result = super().metadata()
        if not self.experimental_settings.history:
            result["history"] = "Latest sample only; original two policy gates retained; evaluation continues"
        if self.experimental_settings.prediction_gain == 0:
            result["policy_improvement"] = "Original two gates and relaxed evaluation update; prediction term removed"
        result["review_case"] = self.case.copy()
        result["prediction_reference"] = "The same prescribed reference function used by this case's physical system"
        return result
