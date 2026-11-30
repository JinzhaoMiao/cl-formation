import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import run_suite
from Postprocessing.mission_timing import TIME
from mas_berl.short_qp_protocol import STOPPING
from Postprocessing.tables import CONDITIONS
from mas_berl.team_timing import PHASES, SIZES, TRIALS, export_record, filename, summarize


def performance_record(condition, trial):
    disturbances = Path(__file__).resolve().parents[1] / 'config/disturbances.json'
    case = dict(method='full', n_agents=4, condition=condition, trial=trial, reference='course',
                scenario_seed=20390100 + trial, disturbance_seed=20490100 + trial,
                duration_s=240, dt_s=.02, implementation='scheme1', prediction_integrator='compiled_rk4',
                prediction_candidates=6, prediction_step_s=.04, prediction_horizon_s=1.2,
                prediction_gain=10., prediction_hold_time_s=.2, policy_period_s=.2, obstacle_motion_prediction=True,
                protocol='paper', osqp_stopping=STOPPING,
                disturbance=json.loads(disturbances.read_text(encoding='utf-8'))[condition],
                blas_threads=dict(OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1))
    return dict(case=case, completed=True, failure=None)


class PairedTeamTimingTests(unittest.TestCase):
    def test_complete_summary_accepts_string_and_path(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            samples = {key: np.full(TIME.size, .002) for key in PHASES}
            for size in SIZES:
                for condition in CONDITIONS:
                    for trial in TRIALS:
                        record = performance_record(condition, trial)
                        record['case']['n_agents'] = size
                        np.savez_compressed(root / filename(size, condition, trial),
                                            record=json.dumps(record), time=TIME, **samples)
            rows = summarize(root)
            self.assertEqual([row['n_agents'] for row in rows], list(SIZES))
            self.assertEqual(summarize(str(root)), rows)
            first = performance_record('nominal', 1)
            first['case']['prediction_gain'] = 0.
            np.savez_compressed(root / filename(4, 'nominal', 1), record=json.dumps(first), time=TIME, **samples)
            with self.assertRaisesRegex(ValueError, 'mismatched team timing record'):
                summarize(root)

    def test_reuse_checks_prediction_intervals_before_launch(self):
        with TemporaryDirectory() as tmp, patch.object(run_suite, 'launch') as launch:
            root = Path(tmp)
            directory = root / 'main' / 'full' / 'nominal' / 'trial001'
            directory.mkdir(parents=True)
            for key, value in (('prediction_step_s', .02), ('prediction_horizon_s', 2.4),
                               ('prediction_gain', 0.), ('prediction_gain', None),
                               ('prediction_step_s', None), ('prediction_horizon_s', None)):
                with self.subTest(key=key, value=value):
                    record = performance_record('nominal', 1)
                    if value is None:
                        del record['case'][key]
                    else:
                        record['case'][key] = value
                    (directory / 'record.json').write_text(json.dumps(record), encoding='utf-8')
                    with self.assertRaisesRegex(ValueError, 'mismatched team timing record'):
                        run_suite.team_timing(root, root / 'main')
            launch.assert_not_called()

    def test_four_agent_cycles_match_the_performance_suite(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for condition in CONDITIONS:
                for trial in TRIALS:
                    record = performance_record(condition, trial)
                    (root / 'record.json').write_text(json.dumps(record), encoding='utf-8')
                    samples = dict(time=TIME)
                    for i, key in enumerate(PHASES, 1):
                        samples[key] = (i + trial + TIME) * 1e-5
                    np.savez(root / 'timeseries.npz', **samples)
                    target = root / filename(4, condition, trial)
                    export_record(root, target, 4, condition, trial)
                    with np.load(target, allow_pickle=False) as team:
                        self.assertEqual(json.loads(team['record'].item()), record)
                        for key, expected in samples.items():
                            np.testing.assert_array_equal(team[key], expected)

    def test_suite_reuses_only_explicit_performance_records(self):
        all_cases = [(n, c, t) for t in TRIALS for c in CONDITIONS for n in SIZES]
        with TemporaryDirectory() as folder:
            output = Path(folder)
            for reuse in (False, True):
                with (self.subTest(reuse=reuse), patch.object(run_suite, 'launch') as launch,
                      patch.object(run_suite, 'export_record') as export,
                      patch.object(run_suite, 'summarize', return_value=[{'runs': 9}])):
                    run_suite.team_timing(output, output / 'performance' if reuse else None)
                    expected = [case for case in all_cases if not reuse or case[0] != 4]
                    launched = [(call.args[4], call.args[2], call.args[6]) for call in launch.call_args_list]
                    self.assertEqual(launched, expected)
                    self.assertCountEqual([call.args[2:] for call in export.call_args_list], all_cases)
            with self.assertRaisesRegex(ValueError, '45'):
                summarize(output)


if __name__ == '__main__':
    unittest.main()
