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
from mas_berl.short_qp_protocol import STOPPING
from Postprocessing.tables import COMPARISON_METHODS, CONDITIONS, METHODS, METRICS, csv_rows, pooled_cycle_table


DISTURBANCES = json.loads((Path(__file__).resolve().parents[1] / 'config/disturbances.json').read_text())


def synthetic_case(directory, method, condition, flag, trial):
    assert flag == '--trial'
    failed = (method, condition, trial) == ('jankovic_pcca', 'adverse_wind', 30)
    case = dict(method=method, condition=condition, trial=trial, n_agents=4, reference='course',
                dt_s=.02, duration_s=240, implementation='scheme1', protocol='paper',
                scenario_seed=20390100+trial, disturbance_seed=20490100+trial,
                disturbance=DISTURBANCES[condition], osqp_stopping=STOPPING,
                blas_threads=dict(OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1))
    if method == 'full':
        case.update(prediction_integrator='compiled_rk4', prediction_candidates=6,
                    prediction_step_s=.04, prediction_horizon_s=1.2, prediction_gain=10.,
                    prediction_hold_time_s=.2, policy_period_s=.2, obstacle_motion_prediction=True)
    if method == 'lin_ddr_mpc':
        case.update(prediction_integrator='compiled_zoh', cost_assembly='compiled_quadratic')
    metrics = dict(method=method, condition=condition, trial=trial, completed=not failed,
                   minimum_obstacle_clearance=1, minimum_agent_center_distance=2, accepted_updates=1)
    metrics.update(dict.fromkeys(METRICS, 1.))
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
    def test_batch_rejects_mismatched_or_missing_prediction_intervals(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for method in COMPARISON_METHODS:
                synthetic_case(root / method / 'nominal' / 'trial001', method, 'nominal', '--trial', 1)
            directory = root / 'full' / 'nominal' / 'trial002'
            record = synthetic_case(directory, 'full', 'nominal', '--trial', 2)
            for key, value in (('prediction_step_s', .02), ('prediction_horizon_s', 2.4),
                               ('prediction_gain', 0.), ('prediction_gain', None),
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

    def test_pooled_table_requires_all_cycles_for_each_method(self):
        rows = [dict(method=m, condition='all', subset='all_completed', attempted_runs='90',
                     completed_runs='90', failed_runs='0', cycles='1080000',
                     mean_ms=2., p95_ms=3., maximum_ms=4.) for m in COMPARISON_METHODS]
        rows[0]['prediction_parameters'] = json.dumps(mission_timing.PAPER_PREDICTION)
        expected = [dict(method=m, mean_ms=2., p95_ms=3., maximum_ms=4.) for m in COMPARISON_METHODS]
        self.assertEqual(pooled_cycle_table(rows), expected)
        for parameters in (None, json.dumps(dict(mission_timing.PAPER_PREDICTION, prediction_gain=0))):
            with self.subTest(parameters=parameters), self.assertRaisesRegex(ValueError, '[Pp]rediction parameters'):
                pooled_cycle_table([dict(rows[0], prediction_parameters=parameters), *rows[1:]])
        for key, value in (('mean_ms', ''), ('p95_ms', 'NaN'), ('maximum_ms', 'inf'),
                           ('mean_ms', -1.), ('p95_ms', 0.), ('mean_ms', 4.1), ('p95_ms', 4.1)):
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, 'timing statistics for full'):
                pooled_cycle_table([dict(rows[0], **{key: value}), *rows[1:]])
        rows[0]['cycles'] = '1079999'
        with self.assertRaisesRegex(ValueError, 'cycles=1080000 for full'):
            pooled_cycle_table(rows)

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
            data = dict(condition=conditions, trial=indices, cycle_seconds=np.full((90, 2), .002))
            for method in COMPARISON_METHODS:
                extra = dict(prediction_parameters=json.dumps(mission_timing.PAPER_PREDICTION)) if method == 'full' else {}
                np.savez(root / (method + '.npz'), method=method, **data, **extra)
            np.testing.assert_allclose([row['mean_ms'] for row in tables.recorded_cycle_table(root)], [2.] * 4)
            np.savez(root / 'full.npz', method='full', **data,
                     prediction_parameters=json.dumps(dict(mission_timing.PAPER_PREDICTION, prediction_gain=0)))
            with self.assertRaisesRegex(ValueError, 'Prediction parameters'):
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
