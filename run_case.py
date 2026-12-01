"""Run one paper case, optionally collecting controller-level timing."""
import argparse
import json
import os
from pathlib import Path

THREAD_VARIABLES = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')
for variable in THREAD_VARIABLES:
    os.environ[variable] = '1'

import numpy as np
from mas_berl.learning_case import learning_configuration, learning_options
from mas_berl import simulation
from mas_berl.benchmark_scenario import randomized_long_course_scenario, long_course_reference_kinematics
from mas_berl.config import PAPER_LEARNING_METHODS, configured_plant, settings
from mas_berl.short_qp_protocol import STOPPING
from Postprocessing.mission_timing import CYCLES, CYCLE_TIMING_END, DT
from Postprocessing.tables import trial_metrics, METHODS, CONDITIONS

def plant(is_learning, n_agents):
    return configured_plant(settings('plant.json' if is_learning else 'baselines.json'), n_agents)


def run(args, directory):
    cycles = simulation.control_cycle_count(args.duration, DT)
    duration = cycles * DT
    parameters = settings('learning.json')
    learned = args.method in PAPER_LEARNING_METHODS
    collect_timing = args.implementation == 'scheme1'
    config = plant(learned, args.agents)
    case = dict(method=args.method, reference='course', condition=args.condition, trial=args.trial,
                n_agents=args.agents, scenario_seed=20390100 + args.trial, disturbance_seed=20490100 + args.trial,
                disturbance=settings('disturbances.json')[args.condition], duration_s=duration,
                plant_parameters=config.plant_parameters(),
                dt_s=DT, implementation='scheme1', protocol='timing' if collect_timing else 'paper',
                cycle_timing_end=CYCLE_TIMING_END,
                osqp_stopping=dict(STOPPING), blas_threads={key:int(os.environ[key]) for key in THREAD_VARIABLES})
    scene = randomized_long_course_scenario(case['scenario_seed'])
    control, learning = [], []
    failure = None
    review_log = []
    options = None
    if learned:
        options = learning_options(args.method, parameters[args.method], full_parameters=parameters['full'])
        learning_settings, overrides = options
        case.update(prediction_integrator='compiled_rk4', prediction_candidates=6,
                    history=learning_settings.history, projection_direction_weight=overrides['projection_direction_weight'],
                    learning_configuration=learning_configuration(learning_settings, overrides),
                    **learning_settings.prediction_parameters())
    elif args.method == 'lin_ddr_mpc':
        case['prediction_integrator'] = 'compiled_zoh'
        case['cost_assembly'] = 'compiled_quadratic'
    try:
        arrays = simulation.run_simulation(config, 'proposed' if learned else args.method,
            duration=duration, dt=DT, seed=case['disturbance_seed'],
            disturbance_profile=case['disturbance']['profile'], disturbance_scale=case['disturbance']['scale'],
            scenario=scene, obstacles=list(scene.obstacles), reference_function=long_course_reference_kinematics,
            learning_case=case if learned else None, controller_options=options, review_log=review_log,
            controller_timing=(control, learning) if collect_timing else None).arrays
    except (simulation.ControllerFailure, simulation.BaselineQPError) as exc:
        if not hasattr(exc, 'partial_arrays'):
            raise
        arrays = exc.partial_arrays
        diagnostics = getattr(exc, 'diagnostics', {})
        failure = dict(message=str(exc), phase=diagnostics.get('failure_phase'), time_s=diagnostics.get('control_time_s'))
        failure.update({key: diagnostics[key] for key in ('agent', 'other_agent', 'obstacle') if key in diagnostics})
    if learned:
        log = review_log[:len(arrays['time'])]
        for source, key in [('evaluation_weights', 'evaluation_weights_after_update'),
                            ('prediction_evaluations', 'prediction_evaluation_count'), ('accepted_updates', 'policy_accept_count')]:
            arrays[key] = np.array([row[source] for row in log])

    fields = ('time','position','velocity','control','reference_position','reference_velocity','desired_position',
              'disturbance','position_error','obstacle_center','obstacle_present','min_agent_clearance','min_obstacle_clearance',
              'taes_weights_after_update','taes_learning_end_time','evaluation_weights_after_update',
              'prediction_evaluation_count','policy_accept_count','cycle_compute_time','critic_compute_time','qp_compute_time')
    np.savez_compressed(directory/'timeseries.npz', **{k:arrays[k] for k in fields if k in arrays})
    if args.method == 'full' and args.agents == 4 and args.condition == 'nominal' and args.trial == 1:
        geometry = dict(config={'agent_radius':config.agent_radius},
                        obstacles=[obstacle.as_serializable_dict() for obstacle in scene.obstacles])
        (directory/'configuration.json').write_text(json.dumps(geometry, indent=2), encoding='utf-8')
    record = dict(case=case, completed=failure is None, failure=failure)
    if cycles == CYCLES:
        record['trial_metrics'] = trial_metrics(case, arrays, failure, config.agent_radius)
    if failure is None and collect_timing:
        assert len(control) == cycles+1 and (not learned or len(learning) == cycles+1)
        controller_ms = 1000*np.array(control[:cycles])
        timing = dict(time_s=arrays['time'][:cycles], cycle_ms=1000*arrays['cycle_compute_time'][:cycles])
        if learned:
            controller_ms += 1000*np.array(learning[:cycles])
            timing['predicting_agents'] = np.count_nonzero(arrays['prediction_evaluation_count'][:cycles] > 0, axis=1)
            timing['accepted_agents'] = arrays['policy_accept_count'][:cycles].sum(axis=1)
        np.savez_compressed(directory/'timing.npz', controller_ms=controller_ms, **timing)
    (directory/'record.json').write_text(json.dumps(record, indent=2, allow_nan=False), encoding='utf-8')
    print(f"{args.method}, {args.condition}, {len(arrays['time'])} samples, completed={failure is None}: {directory}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=METHODS, default='full')
    parser.add_argument('--condition', choices=CONDITIONS, default='nominal')
    parser.add_argument('--trial', type=int, choices=range(1,31), default=1)
    parser.add_argument('--agents', type=int, choices=(4,6,8,10,12), default=4)
    parser.add_argument('--duration', type=float, help='Seconds on the 20 ms grid (default 240, or 16 with --timing).')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--timing', dest='implementation', action='store_const', const='scheme1',
                      help='Record controller timing in addition to whole-cycle time.')
    mode.add_argument('--implementation', choices=('paper','scheme1'), help=argparse.SUPPRESS)
    parser.set_defaults(implementation='paper')
    parser.add_argument('--output', type=Path, required=True, help='New directory for this run')
    args = parser.parse_args()
    if args.duration is None:
        args.duration = 16. if args.implementation == 'scheme1' else 240.
    if (not np.isfinite(args.duration) or not DT <= args.duration <= CYCLES * DT or
            abs(args.duration / DT - round(args.duration / DT)) > simulation.GRID_TOLERANCE_CYCLES):
        parser.error('Duration must be a multiple of 0.02 in [0.02, 240].')
    if args.agents != 4 and (args.method != 'full' or args.trial not in (1, 2, 3)):
        parser.error('The team-size experiment uses the full method and trials 1, 2 or 3.')
    args.output.mkdir(parents=True, exist_ok=False)
    run(args, args.output)


if __name__ == '__main__':
    main()
