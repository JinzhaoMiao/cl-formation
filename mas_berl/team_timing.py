"""Read and write the paired, full-mission cycle measurements for Figure 6."""
import json
from pathlib import Path

import numpy as np

from Postprocessing.mission_timing import CYCLES, TIME, PAPER_PREDICTION, expected_case
from Postprocessing.tables import CONDITIONS

SIZES = (4, 6, 8, 10, 12)
TRIALS = (1, 2, 3)
PHASES = ('cycle_compute_time', 'critic_compute_time', 'qp_compute_time')


def filename(size, condition, trial):
    return f'N{size:02d}_{condition}_Trial{trial:03d}.npz'


def check_case(record, size, condition, trial):
    disturbances = json.loads((Path(__file__).resolve().parents[1] / 'config/disturbances.json').read_text(encoding='utf-8'))
    expected = expected_case('full', condition, trial, size, disturbances[condition])
    case = record['case']
    if (record['completed'] is not True or record['failure'] is not None
            or any(case.get(k) != v for k, v in expected.items())):
        raise ValueError(f'Incomplete or mismatched team timing record: N={size}, {condition}, trial {trial}')


def check_channels(data):
    time = data['time']
    if time.shape != TIME.shape or not np.allclose(time, TIME, rtol=0, atol=1e-10):
        raise ValueError('Expected the 240 s mission on the 20 ms grid, including the terminal sample.')
    for field in PHASES:
        values = data[field]
        if (values.shape != time.shape or not np.isfinite(values[:CYCLES]).all()
                or np.any(values[:CYCLES] < 0)):
            raise ValueError(f'Invalid timing channel: {field}')
    if np.any(data['cycle_compute_time'][:CYCLES] == 0):
        raise ValueError('Invalid zero-duration control cycle.')


def export_record(directory, target, size, condition, trial):
    from .learning_case import learning_options

    settings, _ = learning_options('full')
    if settings.prediction_parameters() != PAPER_PREDICTION:
        raise ValueError('The configured predictor does not match the Figure 6 protocol.')
    record = json.loads((directory / 'record.json').read_text(encoding='utf-8'))
    check_case(record, size, condition, trial)
    with np.load(directory / 'timeseries.npz', allow_pickle=False) as src:
        sample = {key: src[key] for key in ('time', *PHASES)}
    check_channels(sample)
    metadata = {key: record[key] for key in ('case', 'completed', 'failure')}
    np.savez_compressed(target, record=json.dumps(metadata), **sample)


def summarize(directory):
    directory = Path(directory)
    expected = {filename(n, c, t) for n in SIZES for c in CONDITIONS for t in TRIALS}
    if {p.name for p in directory.glob('*.npz')} != expected:
        raise ValueError('Expected one timing archive for each of 45 size, condition and seed combinations.')
    rows = []
    for size in SIZES:
        parts = {key: [] for key in PHASES}
        for condition in CONDITIONS:
            for trial in TRIALS:
                with np.load(directory / filename(size, condition, trial), allow_pickle=False) as data:
                    check_case(json.loads(data['record'].item()), size, condition, trial)
                    arrays = {key: data[key] for key in ('time', *PHASES)}
                check_channels(arrays)
                for key in PHASES:
                    parts[key].append(arrays[key][:CYCLES])
        whole, learning, qp = (np.concatenate(parts[key]) for key in PHASES)
        rows.append(dict(n_agents=size, mean_ms=1000 * whole.mean(), maximum_ms=1000 * whole.max(),
                         learning_mean_ms=1000 * learning.mean(), qp_mean_ms=1000 * qp.mean(),
                         samples=whole.size, repetitions=len(parts[PHASES[0]])))
    return rows
