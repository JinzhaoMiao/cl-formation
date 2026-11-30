"""Summarize 360 four-controller timing records from the 540-case performance suite."""
import argparse
import json
from pathlib import Path

import numpy as np

from mas_berl.short_qp_protocol import STOPPING
from .tables import COMPARISON_METHODS, CONDITIONS, write_csv


DT = .02
CYCLES = 12000
TIME = np.arange(CYCLES + 1) * DT
PAPER_PREDICTION = dict(prediction_gain=10., prediction_step_s=.04, prediction_horizon_s=1.2,
                       prediction_hold_time_s=.2, policy_period_s=.2, obstacle_motion_prediction=True)


def expected_case(method, condition, trial, n_agents, disturbance):
    expected = dict(method=method, condition=condition, trial=trial, reference='course',
                    n_agents=n_agents, dt_s=DT, duration_s=240, implementation='scheme1', protocol='paper',
                    scenario_seed=20390100 + trial, disturbance_seed=20490100 + trial,
                    disturbance=disturbance, osqp_stopping=STOPPING,
                    blas_threads=dict(OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1))
    if method == 'full':
        expected.update(prediction_integrator='compiled_rk4', prediction_candidates=6, **PAPER_PREDICTION)
    elif method == 'lin_ddr_mpc':
        expected.update(prediction_integrator='compiled_zoh', cost_assembly='compiled_quadratic')
    return expected


def read_case(directory, method, condition, trial, disturbance):
    record = json.loads((directory / 'record.json').read_text(encoding='utf-8'))
    case = record['case']
    expected = expected_case(method, condition, trial, 4, disturbance)
    for key, value in expected.items():
        if case.get(key) != value:
            raise ValueError(f'{directory}: expected {key}={value!r}, found {case.get(key)!r}')
    complete = record['completed']
    metrics = record['trial_metrics']
    if (complete is not (record['failure'] is None) or metrics['completed'] is not complete
            or any(metrics[k] != expected[k] for k in ('method', 'condition', 'trial'))):
        raise ValueError(f'{directory}: inconsistent case and performance records')
    with np.load(directory / 'timeseries.npz', allow_pickle=False) as data:
        time = data['time']
        seconds = data['cycle_compute_time']
        if (time.ndim != 1 or len(time) > len(TIME) or seconds.shape != time.shape
                or not np.allclose(time, TIME[:len(time)], rtol=0, atol=1e-10)):
            raise ValueError(f'{directory}: invalid or misaligned control cycle times')
        if not complete:
            if len(time) > CYCLES or not np.isclose(record['failure']['time_s'], len(time)*DT, rtol=0, atol=1e-10):
                raise ValueError(f'{directory}: failed run and saved prefix disagree')
            return None
        if len(time) != len(TIME):
            raise ValueError(f'{directory}: completed mission must cover 0 through 240 s')
        seconds = seconds[:CYCLES]
        if not np.isfinite(seconds).all() or np.any(seconds <= 0):
            raise ValueError(f'{directory}: invalid whole-cycle duration')
        mask = None
        if method == 'full':
            counts = data['prediction_evaluation_count']
            if (counts.shape != (len(TIME), 4) or not np.issubdtype(counts.dtype, np.integer)
                    or np.any(counts < 0)):
                raise ValueError(f'{directory}: expected per-agent prediction counts on the sample grid')
            mask = np.all(counts[:CYCLES] > 0, axis=1)
        return seconds, mask


def cycle_statistics(parts):
    seconds = np.concatenate(parts) if parts else np.empty(0)
    cycles = len(seconds)
    above = int(np.count_nonzero(seconds > DT))
    maximum = float(seconds.max()) if cycles else None
    mean = float(seconds.mean()) if cycles else None
    if cycles and mean > maximum:
        # Roundoff in summing nearly equal durations can put the mean above every sample.
        mean = maximum - float(np.mean(maximum - seconds))
    return dict(cycles=cycles, mean_ms=mean*1000 if cycles else None,
                p95_ms=float(np.percentile(seconds, 95)*1000) if cycles else None,
                maximum_ms=maximum*1000 if cycles else None,
                above_20_ms=above, fraction_above_20_ms=above/cycles if cycles else None)


def mission_timing(directory):
    disturbances = json.loads((Path(__file__).resolve().parents[1] / 'config/disturbances.json').read_text(encoding='utf-8'))
    cases = {}
    for condition in CONDITIONS:
        for trial in range(1, 31):
            cases[condition, trial] = {
                method: read_case(directory / method / condition / f'trial{trial:03d}',
                                  method, condition, trial, disturbances[condition])
                for method in COMPARISON_METHODS
            }
    rows = []
    for condition in (*CONDITIONS, 'all'):
        group = [attempt for (c, _), attempt in cases.items() if condition == 'all' or condition == c]
        matched = [attempt for attempt in group if all(value is not None for value in attempt.values())]
        for method in COMPARISON_METHODS:
            completed = [attempt[method] for attempt in group if attempt[method] is not None]
            samples = dict(all_completed=[seconds for seconds, _ in completed],
                           matched_all=[attempt[method][0] for attempt in matched],
                           matched_four_predictions=[attempt[method][0][attempt['full'][1]] for attempt in matched])
            if method == 'full':
                samples['four_predictions'] = [seconds[mask] for seconds, mask in completed]
            for subset, parts in samples.items():
                rows.append(dict(method=method, condition=condition, subset=subset, attempted_runs=len(group),
                                 completed_runs=len(completed), failed_runs=len(group)-len(completed),
                                 prediction_parameters=json.dumps(PAPER_PREDICTION) if method == 'full' else None,
                                 matched_cases=len(matched), **cycle_statistics(parts)))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='Completed table-II suite directory')
    args = parser.parse_args()
    write_csv(args.directory / 'mission_timing.csv', mission_timing(args.directory))
