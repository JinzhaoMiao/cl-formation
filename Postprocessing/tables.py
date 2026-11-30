"""Recompute Tables II and III and the paired performance differences."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

COMPARISON_METHODS = ('full', 'lin_ddr_mpc', 'yan_clf_ecbf_qp', 'jankovic_pcca')
METHODS = (*COMPARISON_METHODS, 'no_history', 'no_directional_metric')
CONDITIONS = ('nominal', 'correlated_gust', 'adverse_wind')
METRICS = ('position_rmse', 'cumulative_control_energy', 'tracking_settling_time_s',
           'evaluation_stabilization_time_s', 'policy_stabilization_time_s')


def first_persistent(time, inside, latest):
    suffix = np.logical_and.accumulate(inside[::-1])[::-1]
    hits = np.flatnonzero(suffix & (time <= latest))
    return float(time[hits[0]]) if len(hits) else None


def weight_time(time, weights):
    time = np.round(time, 10)
    mean = weights[time >= 230 - 1e-9].mean(axis=0)
    close = np.linalg.norm(weights-mean, axis=2) <= .01*np.maximum(1, np.linalg.norm(mean, axis=1))
    return first_persistent(time, np.all(close, axis=1), 235+1e-9)


def trial_metrics(case, arrays, failure, radius):
    time = arrays['time']
    completed = failure is None and len(time) == 12001 and abs(time[-1]-240) < 1e-9
    result = {key:case[key] for key in ('method', 'condition', 'trial')}
    result.update(completed=bool(completed), recorded_until_s=float(time[-1]) if len(time) else None,
                  failure_phase=(failure or {}).get('phase'), failure_time_s=(failure or {}).get('time_s'),
                  minimum_obstacle_clearance=float(arrays['min_obstacle_clearance'].min()) if len(time) else None,
                  minimum_agent_center_distance=float(arrays['min_agent_clearance'].min()+2*radius) if len(time) else None,
                  accepted_updates=None)
    result.update(dict.fromkeys(METRICS))
    has_weights = 'evaluation_weights_after_update' in arrays
    if has_weights:
        end = arrays['taes_learning_end_time']
        mask = (end <= 240+1e-9) & (np.arange(len(end)) < 12000)
        result['accepted_updates'] = int(arrays['policy_accept_count'][mask].sum())
    if completed:
        errors = arrays['position_error']
        result['position_rmse'] = float(np.sqrt(np.mean(np.sum(errors**2, axis=-1))))
        result['cumulative_control_energy'] = float(np.trapezoid(np.mean(np.sum(arrays['control']**2, axis=-1), axis=1), time))
        result['tracking_settling_time_s'] = first_persistent(time, np.all(np.linalg.norm(errors,axis=-1)<=.5,axis=1), 230.)
        if has_weights:
            result['evaluation_stabilization_time_s'] = weight_time(end[mask], arrays['evaluation_weights_after_update'][mask])
            if result['accepted_updates'] > 0:
                result['policy_stabilization_time_s'] = weight_time(end[mask], arrays['taes_weights_after_update'][mask])
    return result


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def checked_trial(row):
    trial = f"{row['method']}/{row['condition']}/trial{int(row['trial']):03d}"
    status = str(row.get('completed')).strip().lower()
    if status not in ('true', 'false'):
        raise ValueError(f'{trial}: completed must be true or false')
    parsed = dict(row, completed=status == 'true')
    if parsed['completed']:
        for field in (*METRICS, 'minimum_obstacle_clearance', 'minimum_agent_center_distance'):
            value = row.get(field)
            if field in METRICS[2:] and field in row and value in ('', None):
                parsed[field] = None
                continue
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f'{trial}: expected a finite {field}') from exc
            if not np.isfinite(number):
                raise ValueError(f'{trial}: expected a finite {field}')
            parsed[field] = number
    return parsed


def performance(rows):
    rows = [checked_trial(row) for row in rows]
    lookup = {(r['method'], r['condition'], int(r['trial'])):r for r in rows}
    expected = {(m,c,t) for m in METHODS for c in CONDITIONS for t in range(1,31)}
    if set(lookup) != expected or len(rows) != len(expected):
        raise ValueError('Table II requires exactly 540 distinct attempts, including failures.')
    table, pairs, averages = [], [], {}
    for method in METHODS:
        completed = [r for r in rows if r['method'] == method and r['completed']]
        row = dict(method=method, attempted=90, completed=len(completed), failed=90-len(completed))
        for field in ('minimum_obstacle_clearance','minimum_agent_center_distance'):
            row[field] = min((r[field] for r in completed), default=None)
        for metric in METRICS:
            values = {}
            for trial in range(1,31):
                group = [lookup[method,c,trial] for c in CONDITIONS]
                if not all(r['completed'] and r[metric] is not None for r in group):
                    continue
                if metric == 'policy_stabilization_time_s' and any(int(r['accepted_updates'] or 0) == 0 for r in group):
                    continue
                values[trial] = float(np.mean([r[metric] for r in group]))
            averages[method,metric] = values
            numbers = list(values.values())
            row[metric+'_n'] = len(numbers)
            row[metric+'_mean'] = float(np.mean(numbers)) if numbers else None
            if metric in METRICS[:2]:
                row[metric+'_sd'] = float(np.std(numbers,ddof=1)) if len(numbers)>1 else None
        table.append(row)
    for method in METHODS[1:]:
        for metric in METRICS[:2]:
            full, other = averages['full',metric], averages[method,metric]
            trials = sorted(full.keys() & other.keys())
            differences = [other[t]-full[t] for t in trials]
            pairs.append(dict(method=method, reference='full', metric=metric, complete_matched_trials=len(trials),
                              mean_method_minus_full=float(np.mean(differences)) if trials else None))
    return table, pairs


def check_prediction_summary(encoded):
    from .mission_timing import PAPER_PREDICTION

    try:
        parameters = json.loads(encoded)
    except (TypeError, ValueError) as exc:
        raise ValueError('Missing or invalid prediction parameters for Table III.') from exc
    if parameters != PAPER_PREDICTION:
        raise ValueError('Prediction parameters for Table III differ from the paper protocol.')


def recorded_cycle_table(directory):
    from .mission_timing import CYCLES, cycle_statistics
    expected = [(c, t) for c in CONDITIONS for t in range(1, 31)]
    rows = []
    for method in COMPARISON_METHODS:
        with np.load(directory / (method + '.npz'), allow_pickle=False) as data:
            keys = list(zip(data['condition'].tolist(), data['trial'].tolist(), strict=True))
            seconds = data['cycle_seconds']
            if (data['method'].item() != method or keys != expected
                    or seconds.shape != (len(expected), CYCLES)
                    or not np.isfinite(seconds).all() or np.any(seconds <= 0)):
                raise ValueError(f'Incomplete or mismatched full-cycle measurements for {method}')
            if method == 'full':
                if 'prediction_parameters' in data:
                    check_prediction_summary(data['prediction_parameters'].item())
                else:
                    print('Imported cycle measurements: full.npz contains no prediction settings to verify.', file=sys.stderr)
            result = cycle_statistics([seconds.reshape(-1)])
        rows.append(dict(method=method, mean_ms=result['mean_ms'], p95_ms=result['p95_ms'],
                         maximum_ms=result['maximum_ms']))
    return rows


def pooled_cycle_table(rows):
    from .mission_timing import CYCLES

    fields = ('method', 'mean_ms', 'p95_ms', 'maximum_ms')
    pooled = [row for row in rows if row['condition'] == 'all' and row['subset'] == 'all_completed']
    if len(pooled) != len(COMPARISON_METHODS) or {r['method'] for r in pooled} != set(COMPARISON_METHODS):
        raise ValueError('Expected pooled full-cycle measurements for all four methods.')
    runs = 30 * len(CONDITIONS)
    expected = dict(attempted_runs=runs, completed_runs=runs, failed_runs=0, cycles=runs * CYCLES)
    for row in pooled:
        for key, value in expected.items():
            if str(row.get(key)) != str(value):
                raise ValueError(f"Table III requires {key}={value} for {row['method']}, found {row.get(key)}.")
        if row['method'] == 'full':
            check_prediction_summary(row.get('prediction_parameters'))
        try:
            mean, p95, maximum = (float(row[key]) for key in fields[1:])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid Table III timing statistics for {row['method']}.") from exc
        if not all(np.isfinite(v) and 0 < v <= maximum for v in (mean, p95, maximum)):
            raise ValueError(f"Invalid Table III timing statistics for {row['method']}.")
    return [{key: row[key] for key in fields} for row in pooled]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/tables'))
    parser.add_argument('--trials', type=Path, default=Path('results/new-performance/trials.csv'),
                        help='Trial metrics written by the performance suite')
    parser.add_argument('--cycle-data', type=Path,
                        help='Directory of per-method cycle archives; defaults to mission_timing.csv beside --trials')
    args = parser.parse_args()
    if not args.trials.is_file():
        directory = args.trials.parent if not args.trials.parent.exists() else Path('NEW_DIRECTORY')
        metrics_path = directory / 'trials.csv'
        parser.error(f'Trial metrics not found: {args.trials}. Generate trials.csv with '
                     f'python run_suite.py table-II --output "{directory}", then use --trials "{metrics_path}".')
    table, pairs = performance(csv_rows(args.trials))
    if args.cycle_data is None:
        timing_file = args.trials.with_name('mission_timing.csv')
        if not timing_file.is_file():
            parser.error(f'Timing summary not found: {timing_file}. Generate it from the completed main '
                         f'experiment with python -m Postprocessing.mission_timing "{args.trials.parent}"')
        timings = pooled_cycle_table(csv_rows(timing_file))
    else:
        timings = recorded_cycle_table(args.cycle_data)
    for row in table:
        if row['method'] in COMPARISON_METHODS and row['completed'] != row['attempted']:
            parser.error(f"{row['method']}: {args.trials} has {row['completed']} completed runs, "
                         f"but the Table III timing data cover {row['attempted']}.")
    for name, rows in [('table_II', table), ('paired_differences', pairs), ('table_III', timings)]:
        write_csv(args.output/(name+'.csv'), rows)


if __name__ == '__main__':
    main()
