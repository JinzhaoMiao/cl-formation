"""Check controller selection, forecast inputs and a short closed-loop trajectory."""
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from mas_berl import learning_case
import run_case
from mas_berl import prediction_kernel, taes_current_theory as learner
from mas_berl.short_qp_protocol import STOPPING


class StopAfterPrediction(Exception):
    pass


class ProposedControllerTests(unittest.TestCase):
    def test_default_entry_uses_the_compiled_predictor(self):
        kernel = prediction_kernel.require_kernel()
        settings = run_case.settings('learning.json')['full']
        controller_cases = [
            ('full', 4, 30, True, 16.0), ('no_history', 4, 30, False, 16.0),
            ('no_directional_metric', 4, 30, True, 0.0), ('full', 12, 1, True, 16.0),
        ]
        context = dict(time_s=0.0, x=[1.,0.,5.], velocity=[.5,0.,0.], formation_offset=[0.,0.,0.],
                       objects=[dict(center=[2.,1.,5.], velocity=[.1,0.,0.], radius=.5)],
                       A=[], b=[], lower=[-6.]*3, upper=[6.]*3, metric=np.eye(3), input_limit=6.,
                       control_weight=1., basis_scale=1., position_weight=1., velocity_weight=1.,
                       drag=.025, discount_rate=.1)
        for method, size, trial, history, projection_weight in controller_cases:
            with self.subTest(method=method, size=size), TemporaryDirectory() as tmp:
                def inspect_controller(config, initial_weights, family, disturbance_scale, **kwargs):
                    case = kwargs['case']
                    self.assertEqual((case['method'], case['protocol'], case['prediction_integrator']),
                                     (method, 'paper', 'compiled_rk4'))
                    self.assertEqual(case['osqp_stopping'], STOPPING)
                    self.assertEqual(case['prediction_candidates'], 6)
                    controller = learning_case.ReviewController(config, initial_weights, family, disturbance_scale, **kwargs)
                    self.assertIs(case['history'], controller.experimental_settings.history)
                    self.assertEqual(case['projection_direction_weight'], controller.parameters.projection_direction_weight)
                    self.assertEqual(case['prediction_step_s'], controller.experimental_settings.prediction_step)
                    self.assertEqual(case['prediction_horizon_s'], controller.experimental_settings.prediction_horizon)
                    self.assertEqual(case['difference_step'], controller.experimental_settings.difference_step)
                    self.assertEqual(case['collision_loss_weight'], controller.experimental_settings.collision_loss_weight)
                    for key, expected in dict(settings['learning_settings'], history=history).items():
                        self.assertEqual(getattr(controller.experimental_settings, key), expected, key)
                    self.assertEqual(controller.parameters.projection_direction_weight, projection_weight)
                    gradient, detail = learner.prediction_direction(context, [.4,.4,.4], controller.experimental_settings, config)
                    self.assertTrue(np.isfinite(gradient).all())
                    offsets = controller.experimental_settings.difference_step * np.eye(3)
                    np.testing.assert_array_equal(detail['probe_weights'], .4 + np.vstack((offsets, -offsets)))
                    raise StopAfterPrediction

                argv = ['run_case.py','--method',method,'--agents',str(size),'--trial',str(trial),
                        '--output',str(Path(tmp) / 'case')]
                with patch.object(sys, 'argv', argv), patch.object(prediction_kernel, 'KERNEL', wraps=kernel) as native:
                    with patch.object(run_case.simulation, 'ReviewController', inspect_controller):
                        with self.assertRaises(StopAfterPrediction):
                            run_case.main()
                    native.assert_called_once()
                    self.assertEqual(native.call_args.args[3], 6)

    def test_swapped_learning_configurations_stop_before_simulation(self):
        parameters = run_case.settings('learning.json')
        read_settings = run_case.settings
        for method in parameters:
            for other in parameters.keys() - {method}:
                def swapped(filename):
                    if filename == 'learning.json':
                        return dict(parameters, **{method: parameters[other]})
                    return read_settings(filename)

                with self.subTest(method=method, other=other), TemporaryDirectory() as tmp:
                    argv = ['run_case.py', '--method', method, '--output', str(Path(tmp) / 'case')]
                    with (patch.object(sys, 'argv', argv), patch.object(run_case, 'settings', swapped),
                          patch.object(run_case.simulation, 'run_simulation') as simulate):
                        with self.assertRaisesRegex(ValueError, f'{method}: expected'):
                            run_case.main()
                        simulate.assert_not_called()

    def test_each_ablation_changes_only_its_declared_setting(self):
        parameters = run_case.settings('learning.json')
        for method in ('no_history', 'no_directional_metric'):
            for group, key, value in (('learning_settings', 'prediction_gain', 0.),
                                      ('learning_settings', 'learning_rate', 250.),
                                      ('controller_overrides', 'tracking_residual', 24.)):
                other = deepcopy(parameters[method])
                other[group][key] = value
                with self.subTest(method=method, key=key), self.assertRaisesRegex(ValueError, key):
                    learning_case.learning_options(method, other, full_parameters=parameters['full'])
                changed_full = deepcopy(parameters['full'])
                changed_full[group][key] = value
                learning_case.learning_options(method, other, full_parameters=changed_full)

    def test_prediction_matches_individual_central_differences(self):
        config = run_case.plant(True, 4)
        settings = learner.SETTINGS
        weights = np.array([.42, .37, .51])
        context = dict(time_s=0., x=[1., 0., 5.], velocity=[.5, 0., 0.], formation_offset=[0.]*3,
                       objects=[dict(center=[1.2, .1, 5.], velocity=[.1, 0., 0.], radius=.8)],
                       A=[[1., 0., 0.]], b=[1.], lower=[-6.]*3, upper=[6.]*3, metric=np.eye(3),
                       input_limit=6., control_weight=1., basis_scale=1., position_weight=1.,
                       velocity_weight=1., drag=.025, discount_rate=.1)
        gradient, detail = learner.prediction_direction(context, weights, settings, config)
        expected_gradient = np.empty(3)
        for axis in range(3):
            scores = []
            for sign, row in ((1, axis), (-1, axis + 3)):
                probe = weights.copy()
                probe[axis] += sign * settings.difference_step
                individual = learner.finite_weight_loss(context, probe, settings, config)
                for field in ('first_actions', 'final_state', 'tracking', 'energy', 'collision', 'score'):
                    np.testing.assert_array_equal(detail['costs'][field][row], individual[field][0])
                scores.append(individual['score'][0])
            expected_gradient[axis] = (scores[0] - scores[1]) / (2 * settings.difference_step)
        self.assertGreater(np.linalg.norm(expected_gradient), 0.)
        np.testing.assert_array_equal(gradient, expected_gradient)

    def test_direct_simulation_matches_paper_entry(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp) / 'paper'
            argv = ['run_case.py', '--duration', '.64', '--output', str(directory)]
            with patch.object(sys, 'argv', argv):
                run_case.main()
            scene = run_case.randomized_long_course_scenario(20390101)
            result = run_case.simulation.run_simulation(
                run_case.plant(True, 4), 'proposed', duration=.64, dt=.02, seed=20490101,
                scenario=scene, obstacles=list(scene.obstacles), reference_function=run_case.long_course_reference_kinematics,
                disturbance_profile=run_case.settings('disturbances.json')['nominal']['profile'],
                disturbance_scale=run_case.settings('disturbances.json')['nominal']['scale'])
            with np.load(directory / 'timeseries.npz') as cli:
                for key in ('position', 'control', 'taes_weights_after_update'):
                    np.testing.assert_array_equal(result.arrays[key], cli[key])
                self.assertGreater(cli['policy_accept_count'].sum(), 0)

    def test_missing_kernel_stops_before_plant_simulation(self):
        with TemporaryDirectory() as tmp, patch.object(prediction_kernel, 'KERNEL', None):
            for method in ('full','no_history','no_directional_metric'):
                argv = ['run_case.py','--method',method,'--output',str(Path(tmp) / method)]
                with self.subTest(method=method), patch.object(sys, 'argv', argv):
                    with patch.object(run_case.simulation, 'rk4_step') as propagate:
                        with self.assertRaisesRegex(RuntimeError, r'python -m mas_berl\.build_kernels'):
                            run_case.main()
                        propagate.assert_not_called()
