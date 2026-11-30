import json
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from mas_berl import build_kernels
import run_case
from mas_berl.learning_case import ReviewLearningSettings
from mas_berl.taes_policy_evaluation_pilot import PolicyEvaluationSettings
from Postprocessing.tables import CONDITIONS, METHODS, METRICS, performance, trial_metrics


class ReleaseInputTests(unittest.TestCase):
    def test_cycle_statistics_exclude_the_terminal_observation(self):
        arrays = dict(cycle_compute_time=np.array([.020, .030, 1.]),
                      qp_compute_time=np.array([.002, .004, 1.]),
                      critic_compute_time=np.array([.001, .003, 1.]))
        summary = run_case.simulation._timing_summary(arrays, .02)
        self.assertEqual(summary['mean_cycle_compute_time_ms'], 25.)
        self.assertEqual(summary['p95_cycle_compute_time_ms'], 29.5)
        self.assertEqual(summary['maximum_cycle_compute_time_ms'], 30.)
        self.assertEqual(summary['mean_qp_compute_time_ms'], 3.)
        self.assertEqual(summary['mean_critic_compute_time_ms'], 2.)
        self.assertEqual(summary['deadline_miss_count'], 1)
        self.assertEqual(summary['deadline_miss_fraction'], .5)

    def test_certificate_settings_only_constrain_methods_using_the_certificate(self):
        for method, case in run_case.settings('learning.json').items():
            with self.subTest(method=method):
                options = dict(case['learning_settings'], certificate_decay=0., reference_speed_bound=0.)
                ReviewLearningSettings(**options)
                with self.assertRaisesRegex(ValueError, 'learning_rate'):
                    ReviewLearningSettings(**dict(options, learning_rate=0.))
        for key in ('certificate_decay', 'reference_speed_bound'):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                PolicyEvaluationSettings(**{key: 0.})

    def test_representative_figures_require_a_complete_performance_trajectory(self):
        from paper_experiment_plots import plot_figures
        from Postprocessing.mission_timing import TIME, expected_case

        with TemporaryDirectory() as tmp, patch.object(plot_figures, 'REPRESENTATIVE_RUNS', Path(tmp)):
            method = 'jankovic_pcca'
            path = plot_figures.representative_file(method)
            path.parent.mkdir(parents=True)
            case = expected_case(method, 'nominal', 1, 4, run_case.settings('disturbances.json')['nominal'])
            record = dict(case=case, completed=True, failure=None)
            metadata = path.with_name('record.json')
            metadata.write_text(json.dumps(record), encoding='utf-8')
            np.savez(path, time=TIME, position_error=np.zeros((len(TIME), 4, 3)))
            fields = ('time', 'position_error')
            data = plot_figures.representative_arrays(fields, method)
            np.testing.assert_array_equal(data['time'], TIME)
            metadata.write_text(json.dumps(dict(record, completed=False, failure={'phase': 'control'})))
            with self.assertRaisesRegex(ValueError, 'completed nominal trial'):
                plot_figures.representative_arrays(fields, method)
            metadata.write_text(json.dumps(record))
            np.savez(path, time=TIME[:-1])
            with self.assertRaisesRegex(ValueError, '240 s time grid'):
                plot_figures.representative_arrays(fields, method)
            np.savez(path, time=TIME, position_error=np.zeros((len(TIME)-1, 4, 3)))
            with self.assertRaisesRegex(ValueError, 'position_error'):
                plot_figures.representative_arrays(fields, method)

    def test_stable_policy_requires_an_accepted_update(self):
        time = np.arange(12001) * .02
        weights = np.ones((len(time), 1, 3))
        controls = np.zeros_like(weights)
        arrays = dict(time=time, taes_learning_end_time=time + .02, policy_accept_count=np.zeros(len(time)),
                      min_obstacle_clearance=np.ones(len(time)),
                      min_agent_clearance=np.ones(len(time)), position_error=controls, control=controls,
                      evaluation_weights_after_update=weights, taes_weights_after_update=weights)
        case = dict(method='full', condition='nominal', trial=1)
        for accepted, expected in ((0, None), (1, .02)):
            with self.subTest(accepted=accepted):
                arrays['policy_accept_count'][29] = accepted
                record = trial_metrics(case, arrays, None, .25)
                self.assertEqual(record['accepted_updates'], accepted)
                self.assertEqual(record['policy_stabilization_time_s'], expected)
                self.assertEqual(record['evaluation_stabilization_time_s'], .02)

    def test_table_ii_rejects_incomplete_metrics_on_completed_trials(self):
        rows = [dict(method=m, condition=c, trial=t, completed='True', minimum_obstacle_clearance=.1,
                     minimum_agent_center_distance=1., position_rmse=.5, cumulative_control_energy=2.,
                     **dict.fromkeys(METRICS[2:], ''))
                for m in METHODS for c in CONDITIONS for t in range(1, 31)]
        table, _ = performance(rows)
        self.assertEqual((table[0]['position_rmse_n'], table[0]['tracking_settling_time_s_n']), (30, 0))
        for key, value in (('completed', ''), ('completed', 'unknown'), ('position_rmse', ''),
                           ('cumulative_control_energy', 'NaN'), ('minimum_obstacle_clearance', None),
                           ('minimum_agent_center_distance', 'inf')):
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                performance([dict(rows[0], **{key: value}), *rows[1:]])
        table, _ = performance([dict(rows[0], completed='False', position_rmse=''), *rows[1:]])
        self.assertEqual((table[0]['completed'], table[0]['position_rmse_n']), (89, 29))

    def test_representative_reader_checks_the_proposed_prediction_parameters(self):
        from paper_experiment_plots import plot_figures
        from Postprocessing.mission_timing import TIME, expected_case

        case = expected_case('full', 'nominal', 1, 4, run_case.settings('disturbances.json')['nominal'])
        with TemporaryDirectory() as tmp, patch.object(plot_figures, 'REPRESENTATIVE_RUNS', Path(tmp)):
            path = plot_figures.representative_file()
            path.parent.mkdir(parents=True)
            np.savez(path, time=TIME)
            for change in ({}, {'prediction_gain': 0.}, {'prediction_step_s': .02}, {'prediction_horizon_s': 2.4}):
                record = dict(case=dict(case, **change), completed=True, failure=None)
                path.with_name('record.json').write_text(json.dumps(record), encoding='utf-8')
                with self.subTest(change=change):
                    if change:
                        with self.assertRaises(ValueError):
                            plot_figures.representative_arrays(('time',))
                    else:
                        np.testing.assert_array_equal(plot_figures.representative_arrays(('time',))['time'], TIME)

    def test_prediction_hold_is_independent_of_the_review_period(self):
        from mas_berl.learning_case import learning_options
        from mas_berl import prediction_kernel

        settings, _ = learning_options('full')
        context = dict(discount_rate=.08, drag=.025, control_weight=2.25, basis_scale=1.,
                       input_limit=6., position_weight=32., velocity_weight=24.)
        for period, hold in ((.2, .2), (.3, .2), (.3, .12)):
            options = replace(settings, policy_period=period, prediction_hold_time=hold)
            with self.subTest(period=period, hold=hold), patch.object(prediction_kernel, 'KERNEL', return_value=1) as kernel:
                prediction_kernel.integrate(np.zeros((6, 9)), np.zeros((6, 3)), np.zeros((6, 3)),
                    np.empty((0, 3)), np.empty((0, 3)), np.empty(0), context, options,
                    lambda context, elapsed: (np.zeros(3), np.zeros(3)))
                self.assertEqual(kernel.call_args.args[-2:], (.04, hold))
                self.assertEqual(options.prediction_parameters()['policy_period_s'], period)
                self.assertEqual(options.prediction_parameters()['prediction_hold_time_s'], hold)
        for invalid_hold in (0., .03, settings.prediction_horizon):
            with self.subTest(invalid_hold=invalid_hold), self.assertRaises(ValueError):
                replace(settings, prediction_hold_time=invalid_hold)

    def test_only_controller_failures_become_failed_trials(self):
        expected = run_case.simulation.ControllerFailure('QP infeasible',
                    dict(failure_phase='prediction_current_qp', control_time_s=0.))
        unexpected = RuntimeError('missing prediction context')
        for exc in (expected, unexpected):
            exc.partial_arrays = {'time': np.empty(0)}
            with self.subTest(error=type(exc).__name__), TemporaryDirectory() as tmp:
                directory = Path(tmp) / 'case'
                argv = ['run_case.py', '--trial', '2', '--duration', '.02', '--output', str(directory)]
                with patch.object(sys, 'argv', argv), patch.object(run_case.simulation, 'run_simulation', side_effect=exc):
                    if exc is unexpected:
                        with self.assertRaises(RuntimeError) as caught:
                            run_case.main()
                        self.assertIs(caught.exception, unexpected)
                        self.assertFalse((directory / 'record.json').exists())
                    else:
                        run_case.main()
                        record = json.loads((directory / 'record.json').read_text(encoding='utf-8'))
                        self.assertFalse(record['completed'])
                        self.assertEqual(record['failure']['phase'], 'prediction_current_qp')
                        self.assertEqual(record['case']['prediction_gain'], 10.)

    def test_unknown_configuration_field_is_reported(self):
        settings = run_case.settings('baselines.json')
        settings['unknown_field'] = 1
        with patch.object(run_case, 'settings', return_value=settings):
            with self.assertRaisesRegex(ValueError, 'unknown_field'):
                run_case.plant(False, 4)

    def test_kernel_link_flags_follow_compiler_target(self):
        for target, link_math in (('x86_64-pc-windows-msvc', False), ('x86_64-w64-windows-gnu', True)):
            with self.subTest(target=target), TemporaryDirectory() as tmp:
                (Path(tmp) / 'mas_berl').mkdir()
                with (patch.object(build_kernels, '__file__', str(Path(tmp) / 'mas_berl' / 'build_kernels.py')),
                      patch.object(sys, 'argv', ['build_kernels.py', '--cc', 'clang']),
                      patch.object(build_kernels.subprocess, 'check_output', return_value=target),
                      patch.object(build_kernels.subprocess, 'run') as compile_kernel):
                    build_kernels.main()
                self.assertEqual(compile_kernel.call_count, 2)
                for call in compile_kernel.call_args_list:
                    self.assertEqual('-lm' in call.args[0], link_math)
