"""Recompute Tables II and III and the paired performance differences."""
import argparse
import csv
import json
import sys
from math import isclose
from pathlib import Path

import numpy as np
from mas_berl.config import PAPER_LEARNING_METHODS, PAPER_PREDICTION, mismatched_field
from mas_berl.learning_case import expected_learning_configuration

COMPARISON_METHODS = ('full', 'lin_ddr_mpc', 'yan_clf_ecbf_qp', 'jankovic_pcca')
METHODS = (*COMPARISON_METHODS, 'no_history', 'no_directional_metric')
CONDITIONS = ('nominal', 'correlated_gust', 'adverse_wind')
METRICS = ('position_rmse', 'cumulative_control_energy', 'tracking_settling_time_s',
           'evaluation_stabilization_time_s', 'policy_stabilization_time_s')
TRACKING_DEADLINE = 230.
WEIGHT_DEADLINE = 235.
LEARNING_COLUMNS = (*PAPER_LEARNING_METHODS['full'], *PAPER_PREDICTION,
                    'prediction_parameters', 'learning_configuration')
KERNEL_COLUMNS = ('prediction_integrator', 'prediction_candidates', 'cost_assembly')


def first_persistent(time, inside, latest):
    suffix = np.logical_and.accumulate(inside[::-1])[::-1]
    hits = np.flatnonzero(suffix & (time <= latest))
    return float(time[hits[0]]) if len(hits) else None


def weight_time(time, weights):
    time = np.round(time, 10)
    mean = weights[time >= 230 - 1e-9].mean(axis=0)
    close = np.linalg.norm(weights-mean, axis=2) <= .01*np.maximum(1, np.linalg.norm(mean, axis=1))
    return first_persistent(time, np.all(close, axis=1), WEIGHT_DEADLINE+1e-9)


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
        result['tracking_settling_time_s'] = first_persistent(time, np.all(np.linalg.norm(errors,axis=-1)<=.5,axis=1), TRACKING_DEADLINE)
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


def learning_columns(case):
    columns = dict(history=None, projection_direction_weight=None, prediction_parameters=None, learning_configuration=None)
    if case['method'] in PAPER_LEARNING_METHODS:
        columns.update(history=case['history'], projection_direction_weight=case['projection_direction_weight'],
                       prediction_parameters=json.dumps({k: case[k] for k in PAPER_PREDICTION}, sort_keys=True),
                       learning_configuration=json.dumps(case['learning_configuration'], sort_keys=True))
    return columns


def check_settings_object(values, expected, source, *, partial):
    if not isinstance(values, dict) or values.keys() - expected.keys():
        raise ValueError(f'{source}: invalid settings')
    required = {k: expected[k] for k in values} if partial else expected
    key = mismatched_field(values, required)
    if key is not None:
        raise ValueError(f'{source}: expected {key}={required[key]!r}, found {values.get(key)!r}')


def check_method_columns(row, method, protocol, source):
    excluded = [key for key in KERNEL_COLUMNS if key not in protocol]
    if method not in PAPER_LEARNING_METHODS:
        excluded.extend(LEARNING_COLUMNS)
    for key in excluded:
        if row.get(key) not in (None, ''):
            raise ValueError(f'{source}: unexpected {key} for {method}')


def check_declared_value(key, value, expected, source):
    if isinstance(value, str) and not isinstance(expected, str):
        try:
            value = json.loads(value.lower() if isinstance(expected, bool) else value)
        except ValueError:
            pass
    if mismatched_field({key: value}, {key: expected}) is not None:
        raise ValueError(f'{source}: expected {key}={expected!r}, found {value!r}')


def check_learning_columns(row, method, source, *, optional=False):
    from .mission_timing import CYCLE_TIMING_END, protocol_fields
    protocol = dict(protocol_fields(method, 4), cycle_timing_end=CYCLE_TIMING_END)
    check_method_columns(row, method, protocol, source)
    for key, expected in protocol.items():
        if row.get(key) not in (None, ''):
            check_declared_value(key, row[key], expected, source)
    if method not in PAPER_LEARNING_METHODS:
        return
    missing = []
    verified = set()
    identity = PAPER_LEARNING_METHODS[method]
    scalar_settings = dict(identity)
    scalar_settings.update({k: v for k, v in PAPER_PREDICTION.items() if k in row})
    for key, expected in scalar_settings.items():
        value = row.get(key)
        if value is None or value == '':
            missing.append(key)
            continue
        check_declared_value(key, value, expected, source)
        verified.add(key)

    for column, expected in (('prediction_parameters', PAPER_PREDICTION),
                             ('learning_configuration', expected_learning_configuration(method))):
        encoded = row.get(column)
        if encoded is None or encoded == '':
            missing.append(column)
            continue
        try:
            values = json.loads(encoded)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'{source}: invalid {column}') from exc
        if not isinstance(values, dict):
            raise ValueError(f'{source}: invalid {column}')
        location = f'{source}: {column}'
        if column == 'prediction_parameters':
            check_settings_object(values, expected, location, partial=optional)
            verified.update(values)
        else:
            if values.keys() - expected.keys() or (not optional and values.keys() != expected.keys()):
                raise ValueError(f'{location}: expected learning_settings and controller_parameters')
            for group, fields in values.items():
                check_settings_object(fields, expected[group], f'{location}.{group}', partial=optional)
            settings = values.get('learning_settings', {})
            if 'history' in settings:
                verified.add('history')
            if 'projection_direction_weight' in values.get('controller_parameters', {}):
                verified.add('projection_direction_weight')
            for field, required in PAPER_PREDICTION.items():
                name = field.removesuffix('_s')
                if name in settings:
                    if mismatched_field(settings, {name: required}) is not None:
                        raise ValueError(f'{location}: expected {name}={required!r}')
                    verified.add(field)
            if all(group in values and values[group].keys() == fields.keys() for group, fields in expected.items()):
                verified.add(column)

    if optional:
        missing = [k for k in (*identity, *PAPER_PREDICTION, 'learning_configuration')
                   if k not in verified]
    if missing:
        message = f'{source}: unverified settings for {method}: {", ".join(missing)}'
        if not optional:
            raise ValueError(message)
        print(message, file=sys.stderr)


def check_trial_status(row, completed, source):
    from .mission_timing import DT, TIME
    if completed:
        for field in ('failure_phase', 'failure_time_s'):
            if row.get(field) not in (None, ''):
                raise ValueError(f'{source}: completed trial declares {field}')
    duration = TIME[-1]
    value = row.get('failure_time_s')
    failure_time = None if value in (None, '') else float(value)
    if failure_time is not None and not 0 <= failure_time <= duration:
        raise ValueError(f'{source}: failure_time_s outside the mission')
    if 'recorded_until_s' not in row:
        return
    value = row['recorded_until_s']
    last = None if value in (None, '') else float(value)
    if completed:
        valid = last is not None and isclose(last, duration, rel_tol=0, abs_tol=1e-10)
    elif failure_time == 0:
        valid = last is None
    elif failure_time is not None:
        valid = last is not None and last >= 0 and isclose(last + DT, failure_time, rel_tol=0, abs_tol=1e-10)
    else:
        valid = last is None or 0 <= last < duration
    if not valid:
        raise ValueError(f'{source}: recorded_until_s disagrees with the mission status')


def checked_trial(row):
    from .mission_timing import DT, trial_seeds
    trial = f"{row['method']}/{row['condition']}/trial{int(row['trial']):03d}"
    status = str(row.get('completed')).strip().lower()
    if status not in ('true', 'false'):
        raise ValueError(f'{trial}: completed must be true or false')
    check_learning_columns(row, row['method'], trial)
    for key, expected in trial_seeds(int(row['trial'])).items():
        if row.get(key) not in (None, ''):
            check_declared_value(key, row[key], expected, trial)
    parsed = dict(row, completed=status == 'true')
    check_trial_status(row, parsed['completed'], trial)
    if row['method'] not in PAPER_LEARNING_METHODS:
        for field in METRICS[3:]:
            if row.get(field) not in (None, ''):
                raise ValueError(f'{trial}: {field} requires a learning method')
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
        for field, earliest, latest in (('tracking_settling_time_s', 0., TRACKING_DEADLINE),
                                        ('evaluation_stabilization_time_s', DT, WEIGHT_DEADLINE),
                                        ('policy_stabilization_time_s', DT, WEIGHT_DEADLINE)):
            value = parsed[field]
            if value is not None and not earliest <= value <= latest:
                raise ValueError(f'{trial}: {field} must be in [{earliest}, {latest}] s')
        if parsed['policy_stabilization_time_s'] is not None and int(row.get('accepted_updates') or 0) <= 0:
            raise ValueError(f'{trial}: policy_stabilization_time_s requires an accepted policy update')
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


def recorded_cycle_table(directory):
    from .mission_timing import CYCLES, CYCLE_TIMING_END, cycle_statistics, protocol_fields, trial_seeds
    expected = [(c, t) for c in CONDITIONS for t in range(1, 31)]
    rows = []
    for method in COMPARISON_METHODS:
        with np.load(directory / (method + '.npz'), allow_pickle=False) as data:
            if ('cycle_timing_end' not in data or data['cycle_timing_end'].shape != ()
                    or data['cycle_timing_end'].item() != CYCLE_TIMING_END):
                raise ValueError(f'Table III requires cycle_timing_end={CYCLE_TIMING_END} for {method}.')
            conditions, trials = data['condition'], data['trial']
            if (conditions.shape != (len(expected),) or trials.shape != conditions.shape
                    or trials.dtype.kind not in 'iuf'):
                raise ValueError(f'Invalid condition or trial labels for {method}')
            keys = list(zip(conditions.tolist(), trials.tolist()))
            seconds = data['cycle_seconds']
            if (data['method'].shape != () or data['method'].item() != method or set(keys) != set(expected)
                    or seconds.shape != (len(expected), CYCLES)
                    or not np.isfinite(seconds).all() or np.any(seconds <= 0)):
                raise ValueError(f'Incomplete or mismatched full-cycle measurements for {method}')
            metadata = {}
            source = method + '.npz'
            fields = set(protocol_fields(method, 4)).union(KERNEL_COLUMNS, LEARNING_COLUMNS)
            for name in sorted(fields.intersection(data.files)):
                value = data[name]
                if value.shape != ():
                    raise ValueError(f'{source}: expected scalar {name}')
                metadata[name] = value.item()
            check_learning_columns(metadata, method, source, optional=True)
            for name, seeds in trial_seeds(trials.astype(np.int64)).items():
                if name in data and not np.array_equal(data[name], seeds):
                    raise ValueError(f'{source}: {name} does not match the trial labels')
            if keys != expected:
                index = {key: i for i, key in enumerate(keys)}
                seconds = seconds[[index[key] for key in expected]]
            result = cycle_statistics([seconds.reshape(-1)])
        rows.append(dict(method=method, mean_ms=result['mean_ms'], p95_ms=result['p95_ms'],
                         maximum_ms=result['maximum_ms']))
    return rows


def pooled_cycle_table(rows):
    from .mission_timing import CYCLES, CYCLE_TIMING_END

    fields = ('method', 'mean_ms', 'p95_ms', 'maximum_ms')
    pooled = [row for row in rows if row['condition'] == 'all' and row['subset'] == 'all_completed']
    if len(pooled) != len(COMPARISON_METHODS) or {r['method'] for r in pooled} != set(COMPARISON_METHODS):
        raise ValueError('Expected pooled full-cycle measurements for all four methods.')
    runs = 30 * len(CONDITIONS)
    expected = dict(attempted_runs=runs, completed_runs=runs, failed_runs=0, cycles=runs * CYCLES,
                    cycle_timing_end=CYCLE_TIMING_END)
    for row in pooled:
        for key, value in expected.items():
            if str(row.get(key)) != str(value):
                raise ValueError(f"Table III requires {key}={value} for {row['method']}, found {row.get(key)}.")
        check_learning_columns(row, row['method'], 'Table III')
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
