"""Check the performance and timing entry points with fixed controller inputs."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import osqp

import run_case
from mas_berl import scheme1
from mas_berl.short_qp_protocol import STOPPING, solver_algebra


class BaselineRoutingTests(unittest.TestCase):
    def check_entry(self, method, directory, timing):
        settings_seen = []
        solve = osqp.OSQP.solve

        def inspect_solve(solver, *args, **kwargs):
            settings_seen.append({key: getattr(solver.settings, key) for key in STOPPING})
            return solve(solver, *args, **kwargs)

        argv = ['run_case.py', '--method', method, '--duration', '.02', '--trial', '2', '--output', str(directory)]
        if timing:
            argv.append('--timing')
        with patch.object(sys, 'argv', argv), patch.object(osqp.OSQP, 'solve', inspect_solve):
            run_case.main()
        self.assertGreater(solver_algebra.cache_info().hits, 0)
        self.assertTrue(settings_seen)
        self.assertTrue(all(actual == STOPPING for actual in settings_seen))
        case = json.loads((directory / 'record.json').read_text(encoding='utf-8'))['case']
        self.assertEqual(case['implementation'], 'scheme1')
        self.assertEqual(case['osqp_stopping'], STOPPING)
        self.assertEqual(case['protocol'], 'timing' if timing else 'paper')
        self.assertEqual((directory / 'timing.npz').exists(), timing)
        if method == 'lin_ddr_mpc':
            self.assertEqual((case['prediction_integrator'], case['cost_assembly']), ('compiled_zoh', 'compiled_quadratic'))
        with np.load(directory / 'timeseries.npz', allow_pickle=False) as recorded:
            return recorded['control']

    def test_baselines_use_the_same_controller_in_both_protocols(self):
        for method in ('lin_ddr_mpc', 'yan_clf_ecbf_qp', 'jankovic_pcca'):
            with self.subTest(method=method), TemporaryDirectory() as tmp:
                performance = self.check_entry(method, Path(tmp) / 'performance', False)
                timing = self.check_entry(method, Path(tmp) / 'timing', True)
                np.testing.assert_array_equal(performance, timing)

    def test_missing_ddr_library_stops_before_simulation(self):
        with TemporaryDirectory() as tmp, patch.object(scheme1.ctypes, 'CDLL', side_effect=OSError('missing library')):
            for flags in ([], ['--timing']):
                argv = ['run_case.py','--method','lin_ddr_mpc','--output',str(Path(tmp) / f'case{len(flags)}'), *flags]
                with self.subTest(flags=flags), patch.object(sys, 'argv', argv):
                    with patch.object(run_case.simulation, 'rk4_step') as propagate:
                        with self.assertRaisesRegex(RuntimeError, r'python -m mas_berl\.build_kernels'):
                            run_case.main()
                        propagate.assert_not_called()

    def test_unsolved_baseline_qp_records_the_failure_before_plant_propagation(self):
        status = SimpleNamespace(status='primal infeasible', status_val=3, prim_res=1., dual_res=0., iter=10)
        with TemporaryDirectory() as tmp, patch.object(osqp.OSQP, 'solve', return_value=SimpleNamespace(x=None, info=status)):
            for method in ('lin_ddr_mpc', 'yan_clf_ecbf_qp', 'jankovic_pcca'):
                directory = Path(tmp) / method
                argv = ['run_case.py', '--method', method, '--duration', '.02', '--output', str(directory)]
                with self.subTest(method=method), patch.object(sys, 'argv', argv):
                    with patch.object(run_case.simulation, 'rk4_step') as propagate:
                        run_case.main()
                        propagate.assert_not_called()
                    record = json.loads((directory / 'record.json').read_text(encoding='utf-8'))
                    self.assertFalse(record['completed'])
                    self.assertEqual((record['failure']['phase'], record['failure']['time_s']), ('control', 0.))
                    self.assertIn('primal infeasible', record['failure']['message'])
                    with np.load(directory / 'timeseries.npz', allow_pickle=False) as stored:
                        self.assertEqual(stored['time'].size, 0)
