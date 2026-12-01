import json
import sys
import unittest
from dataclasses import replace
from functools import partial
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
    def test_near_grid_duration_uses_the_same_count_for_samples_and_timing(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp) / 'case'
            argv = ['run_case.py', '--method', 'yan_clf_ecbf_qp', '--timing',
                    '--duration', '0.19999999999999996', '--output', str(directory)]
            with patch.object(sys, 'argv', argv):
                run_case.main()
            record = json.loads((directory / 'record.json').read_text())
            self.assertEqual(record['case']['duration_s'], .2)
            self.assertEqual(record['case']['plant_parameters'], run_case.plant(False, 4).plant_parameters())
            with np.load(directory / 'timeseries.npz') as series, np.load(directory / 'timing.npz') as timing:
                np.testing.assert_array_equal(series['time'], np.arange(11) * .02)
                np.testing.assert_array_equal(timing['time_s'], series['time'][:-1])
                self.assertEqual(timing['controller_ms'].size, 10)

    def test_near_mission_duration_writes_trial_metrics(self):
        failure = run_case.simulation.BaselineQPError('QP infeasible')
        failure.partial_arrays = {'time': np.empty(0)}
        failure.diagnostics = dict(failure_phase='control', control_time_s=0.)
        with TemporaryDirectory() as tmp:
            directory = Path(tmp) / 'case'
            argv = ['run_case.py', '--method', 'jankovic_pcca', '--duration', '239.99999999999997',
                    '--output', str(directory)]
            with patch.object(sys, 'argv', argv), patch.object(run_case.simulation, 'run_simulation', side_effect=failure):
                run_case.main()
            record = json.loads((directory / 'record.json').read_text())
            self.assertEqual(record['case']['duration_s'], 240.)
            self.assertFalse(record['trial_metrics']['completed'])

    def test_record_uses_the_plant_passed_to_the_simulator(self):
        read_settings = run_case.settings
        def adjusted(filename):
            values = read_settings(filename)
            if filename == 'plant.json':
                values.update(input_limit=4., control_rate_limit=50., disturbance_bound=.35,
                              disturbance_correlation_time=.5)
            return values

        with TemporaryDirectory() as tmp:
            directory = Path(tmp) / 'case'
            argv = ['run_case.py', '--method', 'full', '--agents', '8', '--trial', '2',
                    '--duration', '.02', '--output', str(directory)]
            with (patch.object(sys, 'argv', argv), patch.object(run_case, 'settings', side_effect=adjusted),
                  patch.object(run_case.simulation, 'run_simulation', wraps=run_case.simulation.run_simulation) as simulate):
                run_case.main()
            config = simulate.call_args.args[0]
            recorded = json.loads((directory / 'record.json').read_text())['case']['plant_parameters']
            self.assertEqual(recorded, dict(drag=config.drag.tolist(), input_limit=4., control_rate_limit=50.,
                                            disturbance_bound=.35, disturbance_correlation_time=.5))
            self.assertEqual(len(recorded['drag']), 8)

    def test_coincident_centers_are_recorded_as_failed_trials(self):
        scene = run_case.randomized_long_course_scenario(20390102)
        positions, velocities = run_case.simulation.initial_state(run_case.plant(True, 4),
                                                                  run_case.long_course_reference_kinematics)
        obstacle = next(item for item in scene.obstacles if item.is_present(0.))
        for method in ('full', 'no_history', 'no_directional_metric'):
            for object_field, expected in (('other_agent', 2), ('obstacle', obstacle.name)):
                with self.subTest(method=method, object_field=object_field), TemporaryDirectory() as tmp:
                    colliding = positions.copy()
                    colliding[0] = positions[1] if object_field == 'other_agent' else obstacle.kinematics(0.)[0]
                    directory = Path(tmp) / 'case'
                    argv = ['run_case.py', '--method', method, '--trial', '2', '--duration', '.02', '--output', str(directory)]
                    with (patch.object(sys, 'argv', argv),
                          patch.object(run_case.simulation, 'initial_state', return_value=(colliding, velocities.copy()))):
                        run_case.main()
                    record = json.loads((directory / 'record.json').read_text())
                    self.assertFalse(record['completed'])
                    self.assertIs(record['case']['history'], method != 'no_history')
                    self.assertEqual(record['case']['projection_direction_weight'],
                                     0. if method == 'no_directional_metric' else 16.)
                    error = record['failure']
                    self.assertEqual((error['phase'], error['time_s'], error['agent'], error[object_field]),
                                     ('safe_domain_exit', 0., 1, expected))
                    with np.load(directory / 'timeseries.npz') as series:
                        self.assertEqual(series['time'].size, 0)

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
            metrics = dict(method=method, condition='nominal', trial=1, completed=True)
            record = dict(case=case, completed=True, failure=None, trial_metrics=metrics)
            metadata = path.with_name('record.json')
            metadata.write_text(json.dumps(record), encoding='utf-8')
            np.savez(path, time=TIME, position_error=np.zeros((len(TIME), 4, 3)))
            fields = ('time', 'position_error')
            data = plot_figures.representative_arrays(fields, method)
            np.testing.assert_array_equal(data['time'], TIME)
            for change, error in ((dict(trial_metrics=dict(metrics, completed=False)), 'trial_metrics'),
                                  (dict(case=dict(case, history=True)), 'history')):
                metadata.write_text(json.dumps(dict(record, **change)))
                with self.assertRaisesRegex(ValueError, error):
                    plot_figures.representative_arrays(fields, method)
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

    def test_error_and_weight_channels_require_every_agent_and_component(self):
        from paper_experiment_plots import plot_figures
        from Postprocessing.mission_timing import TIME, expected_case

        with TemporaryDirectory() as tmp, patch.object(plot_figures, 'REPRESENTATIVE_RUNS', Path(tmp)):
            path = plot_figures.representative_file()
            path.parent.mkdir(parents=True)
            case = expected_case('full', 'nominal', 1, 4, run_case.settings('disturbances.json')['nominal'])
            metrics = dict(method='full', condition='nominal', trial=1, completed=True)
            path.with_name('record.json').write_text(json.dumps(dict(case=case, completed=True, failure=None,
                                                                    trial_metrics=metrics)))
            for key in ('position_error', 'evaluation_weights_after_update', 'taes_weights_after_update'):
                for dims in ((4, 3), (3, 3), (4, 2)):
                    values = np.zeros((len(TIME), *dims))
                    np.savez(path, time=TIME, **{key: values})
                    with self.subTest(key=key, dims=dims):
                        if dims == (4, 3):
                            np.testing.assert_array_equal(plot_figures.representative_arrays((key,))[key], values)
                        else:
                            with self.assertRaisesRegex(ValueError, key):
                                plot_figures.representative_arrays((key,))

    def test_figure_three_leaves_room_for_the_legend_above_the_peak(self):
        from paper_experiment_plots import plot_figures

        time = np.array([0., 120., 240.])
        plot = partial(plot_figures.comfort_band_timeseries.plot, text_engine='native')
        for peak in (1., 3.3):
            def samples(keys, method='full'):
                data = dict.fromkeys(keys, np.zeros_like(time))
                data['time'] = time
                data['position_error'] = np.zeros((len(time), 4, 3))
                if method == 'jankovic_pcca':
                    data['position_error'][1, 0, 0] = peak
                return data

            with (self.subTest(peak=peak), patch.object(plot_figures, 'representative_arrays', samples),
                  patch.object(plot_figures.comfort_band_timeseries, 'plot', plot)):
                figure, _, _ = plot_figures.comparison()
                self.addCleanup(plot_figures.plt.close, figure)
                figure.tight_layout()
                figure.canvas.draw()
                axis = figure.axes[0]
                box = axis.get_legend().get_window_extent(figure.canvas.get_renderer())
                self.assertGreater(box.transformed(axis.transData.inverted()).y0, peak)
                self.assertEqual(axis.lines[-1].get_ydata().max(), peak)
                if peak == 1.:
                    self.assertEqual(axis.get_ylim()[1], 3.2)

    def test_figure_four_plots_contact_and_overlap(self):
        from paper_experiment_plots import plot_figures

        positions = np.zeros((3, 4, 3))
        positions[:, 1, 0] = [.75, .5, .25]
        positions[:, 2:, 0] = [10., 20.]
        centers = np.zeros((3, 1, 3))
        centers[:, 0, 0] = [-3.5, -3.25, 0.]
        data = dict(time=np.array([0., .02, .04]), position=positions, obstacle_center=centers,
                    obstacle_present=np.ones((3, 1), dtype=bool),
                    min_obstacle_clearance=np.array([.25, 0., -3.25]),
                    min_agent_clearance=np.array([.25, 0., -.25]))
        plot = partial(plot_figures.dual_axis_timeseries.plot, text_engine='native')
        with TemporaryDirectory() as tmp:
            geometry = Path(tmp) / 'configuration.json'
            geometry.write_text(json.dumps(dict(config=dict(agent_radius=.25), obstacles=[dict(radius_m=3.)])))
            with (patch.object(plot_figures, 'representative_arrays', return_value=data),
                  patch.object(plot_figures, 'representative_file', return_value=geometry),
                  patch.object(plot_figures.dual_axis_timeseries, 'plot', plot)):
                figure, frame, _ = plot_figures.safety()
        self.addCleanup(plot_figures.plt.close, figure)
        first = frame[frame['method'] == 'Agent 1']
        for axis, column, expected in zip(figure.axes, ('value', 'secondary'),
                                          (data['min_obstacle_clearance'], data['min_agent_clearance']), strict=True):
            np.testing.assert_array_equal(first[column], expected)
            np.testing.assert_array_equal(axis.lines[0].get_ydata(), expected)
            self.assertLess(axis.get_ylim()[0], expected.min())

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
        from Postprocessing.mission_timing import paper_learning_fields
        from Postprocessing.tables import learning_columns

        columns = {m: learning_columns(dict(method=m, **paper_learning_fields(m))) for m in METHODS}
        rows = [dict(method=m, condition=c, trial=t, completed='True', minimum_obstacle_clearance=.1,
                     minimum_agent_center_distance=1., position_rmse=.5, cumulative_control_energy=2.,
                     **columns[m],
                     **dict.fromkeys(METRICS[2:], ''))
                for m in METHODS for c in CONDITIONS for t in range(1, 31)]
        table, _ = performance(rows)
        self.assertEqual((table[0]['position_rmse_n'], table[0]['tracking_settling_time_s_n']), (30, 0))
        for key, value in (('completed', ''), ('completed', 'unknown'), ('position_rmse', ''),
                           ('history', 'False'), ('projection_direction_weight', '0.0'),
                           ('prediction_parameters', ''), ('learning_configuration', ''),
                           ('cumulative_control_energy', 'NaN'), ('minimum_obstacle_clearance', None),
                           ('minimum_agent_center_distance', 'inf')):
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                performance([dict(rows[0], **{key: value}), *rows[1:]])
        table, _ = performance([dict(rows[0], completed='False', position_rmse=''), *rows[1:]])
        self.assertEqual((table[0]['completed'], table[0]['position_rmse_n']), (89, 29))

    def test_table_ii_method_and_time_windows(self):
        from Postprocessing.tables import checked_trial, learning_columns
        from Postprocessing.mission_timing import paper_learning_fields

        for method in METHODS:
            row = dict(method=method, trial=1, condition='nominal', completed=True,
                       minimum_obstacle_clearance=.1, minimum_agent_center_distance=1., position_rmse=.2,
                       cumulative_control_energy=2., tracking_settling_time_s=230.,
                       evaluation_stabilization_time_s=None, policy_stabilization_time_s=None,
                       **learning_columns(dict(method=method, **paper_learning_fields(method))))
            self.assertEqual(checked_trial(row)['tracking_settling_time_s'], 230.)
            for key, low, high in (('tracking_settling_time_s', 0., 230.),
                                   ('evaluation_stabilization_time_s', .02, 235.),
                                   ('policy_stabilization_time_s', .02, 235.)):
                for value in (low, high, low-.02, high+.02, 239.):
                    with self.subTest(method=method, field=key, value=value):
                        candidate = dict(row, **{key: value}, accepted_updates=1)
                        applicable = key == 'tracking_settling_time_s' or method in run_case.PAPER_LEARNING_METHODS
                        if applicable and low <= value <= high:
                            self.assertEqual(checked_trial(candidate)[key], value)
                        else:
                            with self.assertRaisesRegex(ValueError, key):
                                checked_trial(candidate)
            if method in run_case.PAPER_LEARNING_METHODS:
                with self.assertRaisesRegex(ValueError, 'accepted policy update'):
                    checked_trial(dict(row, policy_stabilization_time_s=.02, accepted_updates=0))

    def test_representative_reader_checks_the_proposed_prediction_parameters(self):
        from paper_experiment_plots import plot_figures
        from Postprocessing.mission_timing import TIME, expected_case

        case = expected_case('full', 'nominal', 1, 4, run_case.settings('disturbances.json')['nominal'])
        with TemporaryDirectory() as tmp, patch.object(plot_figures, 'REPRESENTATIVE_RUNS', Path(tmp)):
            path = plot_figures.representative_file()
            path.parent.mkdir(parents=True)
            np.savez(path, time=TIME)
            for change in ({}, {'prediction_gain': 0.}, {'prediction_step_s': .02}, {'prediction_horizon_s': 2.4},
                           {'history': False}, {'projection_direction_weight': 0.}, {'difference_step': .16},
                           {'collision_loss_weight': 8.}):
                record = dict(case=dict(case, **change), completed=True, failure=None,
                              trial_metrics=dict(method='full', condition='nominal', trial=1, completed=True))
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
                        self.assertEqual(record['case']['cycle_timing_end'], 'before_state_lifting')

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
