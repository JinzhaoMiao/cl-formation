"""Summarize 360 four-controller timing records from the 540-case performance suite."""
import argparse
import json
from pathlib import Path

import numpy as np

from mas_berl.config import PAPER_LEARNING_METHODS, PAPER_PREDICTION, configured_plant, mismatched_field, settings
from mas_berl.learning_case import expected_learning_configuration
from mas_berl.short_qp_protocol import STOPPING
from .tables import COMPARISON_METHODS, CONDITIONS, check_method_columns, check_trial_status, learning_columns, write_csv


DT = .02
CYCLES = 12000
CYCLE_TIMING_END = 'before_state_lifting'
TIME = np.arange(CYCLES + 1) * DT


def kernel_fields(method):
    if method in PAPER_LEARNING_METHODS:
        return dict(prediction_integrator='compiled_rk4', prediction_candidates=6)
    if method == 'lin_ddr_mpc':
        return dict(prediction_integrator='compiled_zoh', cost_assembly='compiled_quadratic')
    return {}


def paper_learning_fields(method):
    if method not in PAPER_LEARNING_METHODS:
        return {}
    return dict(**PAPER_LEARNING_METHODS[method], **PAPER_PREDICTION, **kernel_fields(method),
                learning_configuration=expected_learning_configuration(method))


def protocol_fields(method, n_agents):
    return dict(reference='course', n_agents=n_agents, dt_s=DT, duration_s=240,
                plant_parameters=configured_plant(settings('plant.json'), n_agents).plant_parameters(),
                implementation='scheme1', protocol='paper', osqp_stopping=STOPPING,
                blas_threads=dict(OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1),
                **kernel_fields(method))


def trial_seeds(trial):
    return dict(scenario_seed=20390100 + trial, disturbance_seed=20490100 + trial)


def expected_case(method, condition, trial, n_agents, disturbance, *, timing=False):
    expected = dict(method=method, condition=condition, trial=trial, disturbance=disturbance,
                    **trial_seeds(trial), **protocol_fields(method, n_agents))
    expected.update(paper_learning_fields(method))
    if timing:
        expected['cycle_timing_end'] = CYCLE_TIMING_END
    return expected


def check_mission_record(record, expected, source, *, require_metrics=True):
    case = record['case']
    key = mismatched_field(case, expected)
    if key is not None:
        raise ValueError(f'{source}: expected {key}={expected[key]!r}, found {case.get(key)!r}')
    check_method_columns(case, expected['method'], expected, source)
    failure = record['failure']
    complete = record['completed']
    if complete is not (failure is None) or (failure is not None and not isinstance(failure, dict)):
        raise ValueError(f'{source}: inconsistent case and failure records')
    if not require_metrics and 'trial_metrics' not in record:
        return
    metrics = record.get('trial_metrics')
    identity = {key: expected[key] for key in ('method', 'condition', 'trial')}
    if (not isinstance(metrics, dict) or metrics.get('completed') is not complete
            or mismatched_field(metrics, identity) is not None):
        raise ValueError(f'{source}: inconsistent case and performance records (trial_metrics)')
    details = failure or {}
    for field, failure_key in (('failure_phase', 'phase'), ('failure_time_s', 'time_s')):
        if metrics.get(field) != details.get(failure_key):
            raise ValueError(f'{source}: trial metrics disagree with {field} in the failure record')
    check_trial_status(metrics, complete, source)
    return metrics


def check_performance_record(record, directory, method, condition, trial, disturbance, *, timing=False,
                             require_plant=False):
    expected = expected_case(method, condition, trial, 4, disturbance, timing=timing)
    if not require_plant and 'plant_parameters' not in record['case']:
        del expected['plant_parameters']
    return check_mission_record(record, expected, directory)


def read_case(directory, method, condition, trial, disturbance, *, verified_learning=None):
    record = json.loads((directory / 'record.json').read_text(encoding='utf-8'))
    check_performance_record(record, directory, method, condition, trial, disturbance, timing=True)
    if verified_learning is not None and method == 'full':
        columns = learning_columns(record['case'])
        if verified_learning and verified_learning != columns:
            raise ValueError(f'{directory}: inconsistent learning settings across full-method trials')
        verified_learning.update(columns)
    complete = record['completed']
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
    verified_learning = {}
    for condition in CONDITIONS:
        for trial in range(1, 31):
            cases[condition, trial] = {
                method: read_case(directory / method / condition / f'trial{trial:03d}',
                                  method, condition, trial, disturbances[condition], verified_learning=verified_learning)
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
                                 cycle_timing_end=CYCLE_TIMING_END,
                                 **(verified_learning if method == 'full' else learning_columns({'method': method})),
                                 matched_cases=len(matched), **cycle_statistics(parts)))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='Completed table-II suite directory')
    args = parser.parse_args()
    write_csv(args.directory / 'mission_timing.csv', mission_timing(args.directory))
