"""Check the whole-mission timing table without running any physical simulation."""
import io
import json
import sys
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from Postprocessing import mission_timing
import run_suite
from Postprocessing import tables
from mas_berl.config import PAPER_LEARNING_METHODS
from mas_berl.learning_case import learning_configuration, learning_options
from mas_berl.short_qp_protocol import STOPPING
from Postprocessing.tables import COMPARISON_METHODS, CONDITIONS, METHODS, METRICS, csv_rows, pooled_cycle_table


DISTURBANCES = json.loads((Path(__file__).resolve().parents[1] / 'config/disturbances.json').read_text())


def synthetic_case(directory, method, condition, flag, trial):
    assert flag == '--trial'
    failed = (method, condition, trial) == ('jankovic_pcca', 'adverse_wind', 30)
    case = dict(method=method, condition=condition, trial=trial, n_agents=4, reference='course',
                dt_s=.02, duration_s=240, implementation='scheme1', protocol='paper',
                cycle_timing_end='before_state_lifting',
                plant_parameters=dict(drag=[.025, .030, .035, .028], input_limit=6., control_rate_limit=60.,
                                      disturbance_bound=.45, disturbance_correlation_time=.35),
                scenario_seed=20390100+trial, disturbance_seed=20490100+trial,
                disturbance=DISTURBANCES[condition], osqp_stopping=STOPPING,
                blas_threads=dict(OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1))
    if method in ('full', 'no_history', 'no_directional_metric'):
        case.update(history=method != 'no_history', projection_direction_weight=0. if method == 'no_directional_metric' else 16.)
        case.update(prediction_integrator='compiled_rk4', prediction_candidates=6,
                    prediction_step_s=.04, prediction_horizon_s=1.2, prediction_gain=10.,
                    prediction_hold_time_s=.2, policy_period_s=.2, obstacle_motion_prediction=True,
                    difference_step=.08, collision_loss_weight=4.,
                    learning_configuration=learning_configuration(*learning_options(method)))
    if method == 'lin_ddr_mpc':
        case.update(prediction_integrator='compiled_zoh', cost_assembly='compiled_quadratic')
    metrics = dict(method=method, condition=condition, trial=trial, completed=not failed,
                   recorded_until_s=.04 if failed else 240., failure_phase='control' if failed else None,
                   failure_time_s=.06 if failed else None,
                   minimum_obstacle_clearance=1, minimum_agent_center_distance=2, accepted_updates=1)
    metrics.update(dict.fromkeys(METRICS, 1.))
    if method not in PAPER_LEARNING_METHODS:
        metrics.update(accepted_updates=None, evaluation_stabilization_time_s=None, policy_stabilization_time_s=None)
    record = dict(case=case, completed=not failed, trial_metrics=metrics,
                  failure=dict(phase='control', time_s=.06) if failed else None)
    if method in COMPARISON_METHODS:
        directory.mkdir(parents=True)
        (directory / 'record.json').write_text(json.dumps(record), encoding='utf-8')
        n = 3 if failed else 12001
        samples = dict(time=np.arange(n)*.02, cycle_compute_time=np.full(n, .020))
        if not failed:
            samples['cycle_compute_time'][trial] = .030
            samples['cycle_compute_time'][-1] = 1.
        if method == 'full':
            counts = np.zeros((n, 4), dtype=int)
            counts[[trial, -1]] = 1
            counts[0] = [4, 0, 0, 0]
            samples['prediction_evaluation_count'] = counts
        np.savez_compressed(directory / 'timeseries.npz', **samples)
    return record


class MissionTimingTests(unittest.TestCase):
    def test_batch_rejects_mismatched_or_missing_learning_settings(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for method in COMPARISON_METHODS:
                synthetic_case(root / method / 'nominal' / 'trial001', method, 'nominal', '--trial', 1)
            directory = root / 'full' / 'nominal' / 'trial002'
            record = synthetic_case(directory, 'full', 'nominal', '--trial', 2)
            for key, value in (('prediction_step_s', .02), ('prediction_horizon_s', 2.4),
                               ('prediction_gain', 0.), ('prediction_gain', None),
                               ('difference_step', .16), ('difference_step', None),
                               ('collision_loss_weight', 8.), ('collision_loss_weight', None),
                               ('history', False), ('history', None), ('projection_direction_weight', 0.),
                               ('projection_direction_weight', None),
                               ('prediction_step_s', None), ('prediction_horizon_s', None)):
                with self.subTest(key=key, value=value):
                    case = record['case'].copy()
                    if value is None:
                        del case[key]
                    else:
                        case[key] = value
                    (directory / 'record.json').write_text(json.dumps(dict(record, case=case)), encoding='utf-8')
                    with self.assertRaisesRegex(ValueError, key) as error:
                        mission_timing.mission_timing(root)
                    self.assertIn(str(directory), str(error.exception))

    def test_table_ii_rejects_ablation_record_with_full_settings(self):
        for method in ('no_history', 'no_directional_metric'):
            def mislabeled(directory, name, condition, flag, trial):
                record = synthetic_case(directory, name, condition, flag, trial)
                if name == method:
                    record['case'].update(history=True, projection_direction_weight=16.)
                return record

            with self.subTest(method=method), TemporaryDirectory() as tmp:
                with patch.object(run_suite, 'launch', side_effect=mislabeled):
                    with self.assertRaisesRegex(ValueError, method):
                        run_suite.paper_performance(Path(tmp))
                self.assertFalse((Path(tmp) / 'trials.csv').exists())

    def test_failed_ablation_status_survives_csv_round_trip(self):
        method = 'no_directional_metric'
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            record = synthetic_case(root, method, 'nominal', '--trial', 1)
            for failure_time, last in ((.0, None), (.06, .04), (240., 239.98)):
                record.update(completed=False, failure=dict(phase='control', time_s=failure_time))
                record['trial_metrics'].update(completed=False, failure_time_s=failure_time, failure_phase='control',
                                               recorded_until_s=last)
                metrics = mission_timing.check_performance_record(record, root, method, 'nominal', 1,
                                                                  DISTURBANCES['nominal'])
                row = dict(metrics, **tables.learning_columns(record['case']))
                tables.write_csv(root / 'trials.csv', [row])
                saved, = csv_rows(root / 'trials.csv')
                self.assertIs(tables.checked_trial(saved)['completed'], False)
                for change, error in ((dict(completed='True'), 'failure_phase'),
                                      (dict(recorded_until_s='240'), 'recorded_until_s')):
                    with self.assertRaisesRegex(ValueError, error):
                        tables.checked_trial(dict(saved, **change))

    def test_table_ii_checks_shared_ablation_settings_before_pooling(self):
        method = 'no_directional_metric'
        def changed(directory, name, condition, flag, trial):
            record = synthetic_case(directory, name, condition, flag, trial)
            if name == method:
                record['case']['learning_configuration']['learning_settings']['learning_rate'] = 250.
            return record

        with TemporaryDirectory() as tmp, patch.object(run_suite, 'launch', side_effect=changed):
            with self.assertRaisesRegex(ValueError, 'learning_configuration'):
                run_suite.paper_performance(Path(tmp))
            self.assertFalse((Path(tmp) / 'trials.csv').exists())

    def test_performance_entry_collects_all_360_cases_once(self):
        with TemporaryDirectory() as tmp, patch.object(run_suite, 'launch', side_effect=synthetic_case) as launch:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, 'completed_runs=90 for jankovic_pcca, found 89'):
                run_suite.paper_performance(root)
            self.assertTrue((root / 'table_II.csv').is_file())
            self.assertFalse((root / 'table_III.csv').exists())
            self.assertEqual(launch.call_count, 540)
            calls = {(c.args[1], c.args[2], c.args[4]) for c in launch.call_args_list}
            self.assertEqual(calls, {(m, c, t) for m in METHODS for c in CONDITIONS for t in range(1, 31)})
            rows = csv_rows(root / 'mission_timing.csv')
            self.assertEqual(len(rows), 52)
            lookup = {(r['method'], r['condition'], r['subset']): r for r in rows}
            full = lookup['full', 'all', 'all_completed']
            self.assertEqual((int(full['cycles']), int(full['above_20_ms'])), (90*12000, 90))
            self.assertAlmostEqual(float(full['fraction_above_20_ms']), 1/12000)
            self.assertAlmostEqual(float(full['mean_ms']), 20 + 10/12000)
            self.assertEqual((float(full['p95_ms']), float(full['maximum_ms'])), (20., 30.))
            individual = lookup['full', 'all', 'four_predictions']
            self.assertEqual((int(individual['cycles']), int(individual['above_20_ms'])), (90, 90))
            for method in COMPARISON_METHODS:
                paired = lookup[method, 'all', 'matched_four_predictions']
                self.assertEqual((int(paired['cycles']), int(paired['above_20_ms']), int(paired['matched_cases'])),
                                 (89, 89, 89))
                self.assertEqual(int(lookup[method, 'all', 'matched_all']['cycles']), 89*12000)
            pcca = lookup['jankovic_pcca', 'adverse_wind', 'all_completed']
            self.assertEqual((int(pcca['attempted_runs']), int(pcca['completed_runs']), int(pcca['failed_runs'])),
                             (30, 29, 1))
            self.assertEqual(int(pcca['cycles']), 29*12000)
            pooled_pcca = lookup['jankovic_pcca', 'all', 'all_completed']
            pooled_pcca.update(completed_runs=90, failed_runs=0, cycles=90*12000)
            tables.write_csv(root / 'mission_timing.csv', rows)
            destination = root / 'rebuilt'
            argv = ['tables.py', '--trials', str(root / 'trials.csv'), '--output', str(destination)]
            with patch.object(sys, 'argv', argv), redirect_stderr(io.StringIO()) as error:
                with self.assertRaises(SystemExit):
                    tables.main()
            self.assertIn('89 completed runs', error.getvalue())
            self.assertIn('cover 90', error.getvalue())
            self.assertFalse((destination / 'table_III.csv').exists())

    def test_table_ii_rejects_mispaired_or_inconsistent_ablation_before_export(self):
        for method, field in (('no_history', 'scenario_seed'), ('no_history', 'disturbance_seed'),
                              ('no_directional_metric', 'completed'), ('no_directional_metric', 'failure_time_s'),
                              ('no_directional_metric', 'recorded_until_s')):
            def changed(directory, name, condition, flag, trial):
                record = synthetic_case(directory, name, condition, flag, trial)
                if name != method:
                    return record
                if field.endswith('_seed'):
                    record['case'][field] += 1
                else:
                    record.update(completed=False, failure=dict(phase='control', time_s=.06))
                    record['trial_metrics'].update(completed=False, failure_phase='control',
                                                   failure_time_s=.06, recorded_until_s=.04)
                    record['trial_metrics'][field] = True if field == 'completed' else .02
                return record

            with self.subTest(method=method, field=field), TemporaryDirectory() as tmp:
                with patch.object(run_suite, 'launch', side_effect=changed):
                    with self.assertRaisesRegex(ValueError, method):
                        run_suite.paper_performance(Path(tmp))
                self.assertFalse((Path(tmp) / 'trials.csv').exists())

    def test_pooled_table_requires_all_cycles_for_each_method(self):
        rows = [dict(method=m, condition='all', subset='all_completed', attempted_runs='90',
                     completed_runs='90', failed_runs='0', cycles='1080000', cycle_timing_end='before_state_lifting',
                     mean_ms=2., p95_ms=3., maximum_ms=4.) for m in COMPARISON_METHODS]
        rows[0].update(tables.learning_columns(dict(method='full', **mission_timing.paper_learning_fields('full'))))
        expected = [dict(method=m, mean_ms=2., p95_ms=3., maximum_ms=4.) for m in COMPARISON_METHODS]
        self.assertEqual(pooled_cycle_table(rows), expected)
        for key, value in (('history', 'False'), ('projection_direction_weight', '0.0'),
                           ('history', None), ('learning_configuration', None)):
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                pooled_cycle_table([dict(rows[0], **{key: value}), *rows[1:]])
        with self.assertRaisesRegex(ValueError, 'cycle_timing_end'):
            pooled_cycle_table([*rows[:-1], dict(rows[-1], cycle_timing_end='after_state_lifting')])
        for key, value in (('learning_configuration', rows[0]['learning_configuration']),
                           ('n_agents', 8), ('prediction_integrator', 'compiled_rk4')):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                pooled_cycle_table([*rows[:-1], dict(rows[-1], **{key: value})])
        pcca = dict(rows[-1], trial=1, completed=True, learning_configuration=rows[0]['learning_configuration'])
        with self.assertRaisesRegex(ValueError, 'learning_configuration'):
            tables.checked_trial(pcca)
        for parameters in (None, json.dumps(dict(mission_timing.PAPER_PREDICTION, prediction_gain=0))):
            with self.subTest(parameters=parameters), self.assertRaisesRegex(ValueError, 'prediction_parameters'):
                pooled_cycle_table([dict(rows[0], prediction_parameters=parameters), *rows[1:]])
        for key, value in (('mean_ms', ''), ('p95_ms', 'NaN'), ('maximum_ms', 'inf'),
                           ('mean_ms', -1.), ('p95_ms', 0.), ('mean_ms', 4.1), ('p95_ms', 4.1)):
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, 'timing statistics for full'):
                pooled_cycle_table([dict(rows[0], **{key: value}), *rows[1:]])
        rows[0]['cycles'] = '1079999'
        with self.assertRaisesRegex(ValueError, 'cycles=1080000 for full'):
            pooled_cycle_table(rows)

    def test_cycle_endpoint_is_required_for_each_method(self):
        with TemporaryDirectory() as tmp:
            for method in COMPARISON_METHODS:
                directory = Path(tmp) / method
                record = synthetic_case(directory, method, 'nominal', '--trial', 1)
                for endpoint in ('after_state_lifting', None):
                    with self.subTest(method=method, endpoint=endpoint):
                        case = record['case'].copy()
                        if endpoint is None:
                            del case['cycle_timing_end']
                        else:
                            case['cycle_timing_end'] = endpoint
                        (directory / 'record.json').write_text(json.dumps(dict(record, case=case)))
                        with self.assertRaisesRegex(ValueError, 'cycle_timing_end'):
                            mission_timing.read_case(directory, method, 'nominal', 1, DISTURBANCES['nominal'])

    def test_rejects_wrong_seed_or_incomplete_grid(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp) / 'case'
            record = synthetic_case(directory, 'full', 'nominal', '--trial', 1)
            args = (directory, 'full', 'nominal', 1, DISTURBANCES['nominal'])
            record['case']['scenario_seed'] += 1
            (directory / 'record.json').write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, 'scenario_seed'):
                mission_timing.read_case(*args)
            record['case']['scenario_seed'] -= 1
            del record['case']['prediction_candidates']
            (directory / 'record.json').write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, 'prediction_candidates'):
                mission_timing.read_case(*args)
            record['case']['prediction_candidates'] = 6
            (directory / 'record.json').write_text(json.dumps(record))
            np.savez(directory / 'timeseries.npz', time=[0.], cycle_compute_time=[.02])
            with self.assertRaisesRegex(ValueError, '240 s'):
                mission_timing.read_case(*args)

    def test_external_cycle_import_checks_declared_prediction_settings(self):
        with TemporaryDirectory() as tmp, patch.object(mission_timing, 'CYCLES', 2):
            root = Path(tmp)
            trials = [(c, t) for c in CONDITIONS for t in range(1, 31)]
            conditions, indices = zip(*trials)
            data = dict(condition=conditions, trial=indices, cycle_seconds=np.full((90, 2), .002),
                        cycle_timing_end='before_state_lifting')
            for method in COMPARISON_METHODS:
                extra = dict(prediction_parameters=json.dumps(mission_timing.PAPER_PREDICTION)) if method == 'full' else {}
                np.savez(root / (method + '.npz'), method=method, **data, **extra)
            with redirect_stderr(io.StringIO()) as warning:
                np.testing.assert_allclose([row['mean_ms'] for row in tables.recorded_cycle_table(root)], [2.] * 4)
            self.assertIn('history', warning.getvalue())
            self.assertNotIn('prediction_parameters', warning.getvalue())
            complete = tables.learning_columns(dict(method='full', **mission_timing.paper_learning_fields('full')))
            np.savez(root / 'full.npz', method='full', **data, history=True, difference_step=.08,
                     prediction_parameters=json.dumps({'collision_loss_weight': 4.}))
            with redirect_stderr(io.StringIO()) as warning:
                tables.recorded_cycle_table(root)
            self.assertIn('projection_direction_weight', warning.getvalue())
            for verified in ('history', 'difference_step', 'collision_loss_weight'):
                self.assertNotIn(verified, warning.getvalue())
            partial = dict(learning_settings=dict(history=True, difference_step=.08),
                           controller_parameters=dict(projection_direction_weight=16.))
            np.savez(root / 'full.npz', method='full', **data, learning_configuration=json.dumps(partial))
            with redirect_stderr(io.StringIO()) as warning:
                tables.recorded_cycle_table(root)
            self.assertIn('learning_configuration', warning.getvalue())
            self.assertIn('collision_loss_weight', warning.getvalue())
            self.assertNotIn('projection_direction_weight', warning.getvalue())
            self.assertNotIn('difference_step', warning.getvalue())
            partial['learning_settings']['history'] = False
            np.savez(root / 'full.npz', method='full', **data, learning_configuration=json.dumps(partial))
            with self.assertRaisesRegex(ValueError, 'history'):
                tables.recorded_cycle_table(root)
            np.savez(root / 'full.npz', method='full', **data, **complete)
            with redirect_stderr(io.StringIO()) as warning:
                self.assertEqual(tables.recorded_cycle_table(root)[0]['mean_ms'], 2.)
            self.assertEqual(warning.getvalue(), '')
            for key, value in (('history', False), ('projection_direction_weight', 0.), ('difference_step', .16),
                               ('n_agents', 8), ('prediction_candidates', 5),
                               ('prediction_parameters', json.dumps({'collision_loss_weight': 8.}))):
                np.savez(root / 'full.npz', method='full', **data, **dict(complete, **{key: value}))
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                    tables.recorded_cycle_table(root)
            np.savez(root / 'full.npz', method='full', **data, **complete)
            baseline = 'jankovic_pcca'
            archive = dict(data, method=baseline)
            np.savez(root / (baseline + '.npz'), **archive, **complete)
            with self.assertRaisesRegex(ValueError, baseline):
                tables.recorded_cycle_table(root)
            for endpoint in ('after_state_lifting', None):
                if endpoint is None:
                    del archive['cycle_timing_end']
                else:
                    archive['cycle_timing_end'] = endpoint
                np.savez(root / (baseline + '.npz'), **archive)
                with self.subTest(endpoint=endpoint), self.assertRaisesRegex(ValueError, 'cycle_timing_end'):
                    tables.recorded_cycle_table(root)
            np.savez(root / 'full.npz', method='full', **data,
                     prediction_parameters=json.dumps(dict(mission_timing.PAPER_PREDICTION, prediction_gain=0)))
            with self.assertRaisesRegex(ValueError, 'prediction_parameters'):
                tables.recorded_cycle_table(root)

    def test_cycle_archive_pairs_are_independent_of_row_order(self):
        with TemporaryDirectory() as tmp, patch.object(mission_timing, 'CYCLES', 2):
            root = Path(tmp)
            conditions = np.repeat(CONDITIONS, 30)
            trials = np.tile(np.arange(1, 31, dtype=np.int16), 3)
            seconds = np.arange(1, 181).reshape(90, 2) / 10000
            full = tables.learning_columns(dict(method='full', **mission_timing.paper_learning_fields('full')))
            def archive(method, indices):
                return dict(method=method, condition=conditions[indices], trial=trials[indices],
                            cycle_seconds=seconds[indices], cycle_timing_end='before_state_lifting',
                            **mission_timing.trial_seeds(trials[indices].astype(np.int64)),
                            **mission_timing.kernel_fields(method), **(full if method == 'full' else {}))

            order = np.arange(90)
            for method in COMPARISON_METHODS:
                np.savez(root / (method + '.npz'), **archive(method, order))
            expected = tables.recorded_cycle_table(root)
            trial_first = order.reshape(3, 30).T.ravel()
            for method in COMPARISON_METHODS:
                np.savez(root / (method + '.npz'), **archive(method, trial_first))
            self.assertEqual(tables.recorded_cycle_table(root), expected)
            for indices in (trial_first[:-1], np.append(trial_first[:-1], trial_first[0])):
                np.savez(root / 'full.npz', **archive('full', indices))
                with self.assertRaises(ValueError):
                    tables.recorded_cycle_table(root)
            data = archive('full', trial_first)
            data['disturbance_seed'][0] += 1
            np.savez(root / 'full.npz', **data)
            with self.assertRaisesRegex(ValueError, 'disturbance_seed'):
                tables.recorded_cycle_table(root)

    def test_empty_subset_reports_undefined_fraction(self):
        row = mission_timing.cycle_statistics([np.empty(0)])
        self.assertEqual((row['cycles'], row['above_20_ms']), (0, 0))
        for key in ('mean_ms', 'p95_ms', 'maximum_ms', 'fraction_above_20_ms'):
            self.assertIsNone(row[key])

    def test_roundoff_does_not_put_the_mean_above_identical_cycles(self):
        row = mission_timing.cycle_statistics([np.full(90 * mission_timing.CYCLES, .001)])
        self.assertAlmostEqual(row['mean_ms'], 1.)
        self.assertLessEqual(row['mean_ms'], row['maximum_ms'])
        self.assertEqual((row['p95_ms'], row['maximum_ms']), (1., 1.))
