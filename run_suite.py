"""Run a requested experiment suite sequentially, one fresh process per case."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from Postprocessing.mission_timing import check_performance_record, mission_timing
from mas_berl.config import PAPER_LEARNING_METHODS
from mas_berl.learning_case import check_paper_learning_options
from mas_berl.team_timing import SIZES, TRIALS, export_record, filename, summarize
from Postprocessing.tables import CONDITIONS, METHODS, learning_columns, performance, pooled_cycle_table, write_csv

ENTRY = Path(__file__).resolve().with_name('run_case.py')


def launch(directory, method, condition, *options):
    subprocess.run([sys.executable, '-B', str(ENTRY), '--method', method, '--condition', condition,
                    '--output', str(directory), *map(str, options)], check=True)
    return json.loads((directory/'record.json').read_text(encoding='utf-8'))


def paper_performance(output):
    disturbances = json.loads((ENTRY.parent / 'config/disturbances.json').read_text(encoding='utf-8'))
    for method in PAPER_LEARNING_METHODS:
        check_paper_learning_options(method)
    rows = []
    for trial in range(1,31):
        for condition in CONDITIONS:
            for method in METHODS:
                directory = output/method/condition/f'trial{trial:03d}'
                record = launch(directory, method, condition, '--trial', trial)
                metrics = check_performance_record(record, directory, method, condition, trial,
                                                   disturbances[condition], require_plant=True)
                rows.append(dict(metrics, **learning_columns(record['case'])))
    table, pairs = performance(rows)
    write_csv(output/'trials.csv', rows)
    write_csv(output/'table_II.csv', table)
    write_csv(output/'paired_differences.csv', pairs)
    measurements = mission_timing(output)
    write_csv(output/'mission_timing.csv', measurements)
    write_csv(output/'table_III.csv', pooled_cycle_table(measurements))


def team_timing(output, performance_runs=None):
    check_paper_learning_options('full')
    if performance_runs is not None:
        for trial in TRIALS:
            for condition in CONDITIONS:
                directory = performance_runs / 'full' / condition / f'trial{trial:03d}'
                export_record(directory, output / filename(4, condition, trial), 4, condition, trial)
    for trial in TRIALS:
        for condition in CONDITIONS:
            for size in SIZES:
                if size == 4 and performance_runs is not None:
                    continue
                target = output / filename(size, condition, trial)
                directory = output / 'cases' / target.stem
                launch(directory, 'full', condition, '--agents', size, '--trial', trial)
                export_record(directory, target, size, condition, trial)
    write_csv(output / 'team_timing.csv', summarize(output))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('suite', choices=('table-II', 'team-timing'))
    parser.add_argument('--output', type=Path, required=True, help='New output directory')
    parser.add_argument('--performance-runs', type=Path,
                        help='Reuse nine four-agent timing records from the main experiment.')
    args = parser.parse_args()
    if args.performance_runs is not None and args.suite != 'team-timing':
        parser.error('--performance-runs is only used by team-timing.')
    args.output.mkdir(parents=True, exist_ok=False)
    if args.suite == 'table-II':
        paper_performance(args.output)
    else:
        team_timing(args.output, args.performance_runs)
