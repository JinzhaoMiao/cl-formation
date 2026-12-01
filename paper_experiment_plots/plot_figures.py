"""Redraw Figures 2–6 from the recorded measurements."""
import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
from PIL import Image, ImageChops
import numpy as np
import pandas as pd
from paper_experiment_plots.common import FIGURE_SIZE, save_figure, style_for
from paper_experiment_plots.templates import (
    comfort_band_timeseries, dual_axis_timeseries,
)
from paper_experiment_plots.templates.measurement_panels import (
    recorded_time_ticks, compact_legend, ProjectedTrajectoryScene,
    stacked_timeseries, time_window_inset, single_series_bars,
)

from Postprocessing.mission_timing import TIME, check_performance_record
from mas_berl.config import settings
from mas_berl.team_timing import summarize

WINDOW_STATS = Path('results/new-team')
REPRESENTATIVE_RUNS = Path('results/new-performance')
DISPLAY_END = 240.

def representative_file(method='full', filename='timeseries.npz'):
    return REPRESENTATIVE_RUNS / method / 'nominal/trial001' / filename


def representative_arrays(keys, method='full'):
    path = representative_file(method)
    record = json.loads(path.with_name('record.json').read_text(encoding='utf-8'))
    if record['completed'] is not True:
        raise ValueError(f'{path.parent}: expected the completed nominal trial 1 for {method}')
    check_performance_record(record, path.parent, method, 'nominal', 1, settings('disturbances.json')['nominal'])
    with np.load(path, allow_pickle=False) as data:
        time = data['time']
        if time.shape != TIME.shape or not np.allclose(time, TIME, rtol=0, atol=1e-10):
            raise ValueError(f'{path}: expected the complete 0 to 240 s time grid')
        result = {key: time if key == 'time' else data[key] for key in keys}
    for key, values in result.items():
        if values.shape[:1] != time.shape:
            raise ValueError(f'{path}: {key} does not cover the complete time grid')
        if key in ('position_error', 'evaluation_weights_after_update', 'taes_weights_after_update'):
            shape = (time.size, record['case']['n_agents'], 3)
            if values.shape != shape:
                raise ValueError(f'{path}: expected {key} with shape {shape}, found {values.shape}')
    return result


def paper_figure_bounds(figure):
    """Measure the rendered vector content, including tick labels and legends."""
    dpi = 360
    probe_box = figure.bbox_inches.padded(0.25)
    with TemporaryDirectory() as folder:
        probe = Path(folder) / 'bounds'
        figure.savefig(probe.with_suffix('.pdf'), bbox_inches=probe_box, pad_inches=0)
        subprocess.run(['pdftoppm', '-r', str(dpi), '-png', '-singlefile',
                        str(probe.with_suffix('.pdf')), str(probe)], check=True)
        with Image.open(probe.with_suffix('.png')) as preview:
            white = Image.new('RGB', preview.size, 'white')
            left, top, right, bottom = ImageChops.difference(preview.convert('RGB'), white).getbbox()
    side_pad, top_pad, bottom_pad = 10 / 72, 1 / 72, 0.5 / 72
    return Bbox.from_extents(probe_box.x0 + left / dpi - side_pad,
                             probe_box.y1 - bottom / dpi - bottom_pad,
                             probe_box.x0 + right / dpi + side_pad,
                             probe_box.y1 - top / dpi + top_pad)


def formation():
    from matplotlib.lines import Line2D

    data = representative_arrays(('time', 'position', 'reference_position', 'obstacle_center', 'obstacle_present'))
    config = json.loads(representative_file(filename='configuration.json').read_text(encoding='utf-8-sig'))
    selected = data['time'] <= DISPLAY_END + 1e-9
    time = data['time'][selected]
    positions = data['position'][selected]
    reference = data['reference_position'][selected]
    centers = data['obstacle_center'][selected]
    present = data['obstacle_present'][selected].astype(bool)
    obstacles = config['obstacles']
    radii = np.array([obstacle['radius_m'] for obstacle in obstacles])
    assert len(time) == 12001 and abs(time[0]) < 1e-9 and abs(time[-1]-DISPLAY_END) < 1e-9
    assert positions.shape == (len(time), 4, 3)
    assert np.isfinite(positions).all() and np.isfinite(reference).all()
    assert centers.shape == (len(time), len(obstacles), 3) and present.any(axis=0).all()
    distances = np.linalg.norm(positions[:, :, None, :] - centers[:, None, :, :], axis=-1).min(axis=1)
    nearest = np.argmin(np.where(present, distances, np.inf), axis=0)
    snapshots = centers[nearest, np.arange(len(obstacles))]
    assert present[nearest, np.arange(len(obstacles))].all()
    kinds = ['temporary' if obstacle['active_intervals_s'] else
             'moving' if obstacle['motion_amplitude_m'] > 0 else 'static'
             for obstacle in obstacles]
    obstacle_colors = dict(static='#91AAC2', moving='#58AAA6', temporary='#A08AC2')
    scene = ProjectedTrajectoryScene(elevation=35, azimuth=-52, length=1.10, height=.80)
    scene.fit(np.concatenate((positions.reshape(-1,3), reference, centers[present])), snapshots, radii)
    figure, axis = scene.figure, scene.axis
    frames = []
    scene.frame()
    scene.obstacles(snapshots, radii, [obstacle_colors[kind] for kind in kinds])
    details = []
    for k, (obstacle, kind) in enumerate(zip(obstacles, kinds, strict=True)):
        index = int(nearest[k])
        point = snapshots[k]
        frames.append(pd.DataFrame(dict(time=[time[index]], method=[obstacle['name']],
            x=[point[0]], y=[point[1]], z=[point[2]], record_type=[kind+'_obstacle'], radius_m=[radii[k]])))
        details.append(dict(name=obstacle['name'], kind=kind, radius_m=float(radii[k]),
                            snapshot_time_s=float(time[index]), center_m=point.tolist()))
        if kind == 'moving':
            active = np.flatnonzero(present[:, k])
            component = int(np.argmax(np.ptp(centers[active, k], axis=0)))
            ends = active[[np.argmin(centers[active, k, component]), np.argmax(centers[active, k, component])]]
            path = centers[ends, k]
            direction = path[1] - path[0]
            # Motion in the saved scenario is along a fixed line; its observed
            # extrema describe the complete spatial range without overplotting cycles.
            cross = np.cross(centers[active, k] - path[0], direction)
            np.testing.assert_allclose(cross, 0, atol=1e-10, rtol=0)
            scene.line(path, color=obstacle_colors['moving'], linestyle='--',
                       linewidth=0.65, zorder=1.7)
            frames.append(pd.DataFrame(dict(time=time[ends], method=obstacle['name'],
                x=path[:, 0], y=path[:, 1], z=path[:, 2], record_type='motion_range', radius_m=radii[k])))
    def endpoint_markers(xyz, color):
        scene.line(xyz[[0]], linestyle='None', marker='o', markersize=3.6,
                   markerfacecolor='white', markeredgecolor=color, markeredgewidth=.85,
                   label='_nolegend_', zorder=3.5)
        scene.line(xyz[[-1]], linestyle='None', marker='D', markersize=3.6,
                   markerfacecolor='white', markeredgecolor=color, markeredgewidth=.85,
                   label='_nolegend_', zorder=3.6)

    occlusion_counts = {}
    for i in range(positions.shape[1]):
        style = style_for(i)
        xyz = positions[:, i]
        label = f'UAV {i+1}'
        hidden = ~scene.visible(xyz, snapshots, radii)
        visible = xyz.copy()
        visible[hidden] = np.nan
        occlusion_counts[label] = int(hidden.sum())
        scene.line(xyz, color=style['color'], linestyle='-',
                   linewidth=0.85, alpha=0.16, zorder=2.8)
        scene.line(visible, color=style['color'], linestyle='-',
                   linewidth=0.85, label=label, zorder=3)
        endpoint_markers(xyz, style['color'])
        frames.append(pd.DataFrame(dict(time=time, method=label, x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2],
                                       record_type='trajectory', radius_m=0.0)))
    hidden = ~scene.visible(reference, snapshots, radii)
    visible = reference.copy()
    visible[hidden] = np.nan
    occlusion_counts['Reference'] = int(hidden.sum())
    scene.line(reference, color='#000000', linestyle='--', linewidth=0.8, alpha=0.16, zorder=2.7)
    scene.line(visible, color='#000000', linestyle='--', linewidth=0.8, label='Reference', zorder=2.9)
    endpoint_markers(reference, '#000000')
    frames.append(pd.DataFrame(dict(time=time, method='Reference', x=reference[:, 0], y=reference[:, 1], z=reference[:, 2],
                                   record_type='trajectory', radius_m=0.0)))
    handles, labels = axis.get_legend_handles_labels()
    assert labels == ['UAV 1', 'UAV 2', 'UAV 3', 'UAV 4', 'Reference']
    for kind, label in (('static', 'Static obstacles'), ('moving', 'Moving obstacles'), ('temporary', 'Temporary obstacles')):
        handles.append(Line2D([], [], color=obstacle_colors[kind], marker='o', markersize=3.5,
                              linewidth=0.8, linestyle='None'))
        labels.append(label)
    path_legend = compact_legend(axis, handles=handles[:5], labels=labels[:5], loc='upper left',
        bbox_to_anchor=(.035,.94), bbox_transform=axis.transAxes, ncol=1,
        handlelength=1.6, borderpad=.4, labelspacing=.28, handletextpad=.5)
    axis.add_artist(path_legend)
    obstacle_legend = compact_legend(axis, handles=handles[5:], labels=labels[5:], loc='upper right',
        bbox_to_anchor=(.99,.94), bbox_transform=axis.transAxes, ncol=1,
        handlelength=1, handletextpad=.35, borderpad=.4, labelspacing=.28)
    # Keep both legends inside the canvas without covering recorded paths.
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    for legend in (path_legend, obstacle_legend):
        box = legend.get_window_extent(renderer).transformed(axis.transAxes.inverted())
        assert 0 <= box.x0 < box.x1 <= 1 and 0 <= box.y0 < box.y1 <= 1
        for xyz in (*positions.transpose(1, 0, 2), reference):
            projected = scene.project(xyz)[:, :2]
            assert not np.any((projected[:, 0] >= box.x0) & (projected[:, 0] <= box.x1)
                              & (projected[:, 1] >= box.y0) & (projected[:, 1] <= box.y1))
    frame = pd.concat(frames, ignore_index=True)
    return figure, frame, dict(template='measurement-panels/projected-spatial-trajectory',
        open_source='https://github.com/rougier/matplotlib-3d',
        open_source_license='BSD-2-Clause; retained with the adapted geometry module',
        camera=dict(projection='orthographic', elevation_degrees=35, azimuth_degrees=-52,
                    equal_spatial_scale=False, box_aspect=[1.10,1.0,.80]),
        time_range_s=[float(time[0]), float(time[-1])], agents=4, coordinate_units='m',
        samples_per_trajectory=len(time), obstacles=len(obstacles),
        obstacle_counts={kind:kinds.count(kind) for kind in obstacle_colors},
        obstacle_palette=obstacle_colors,
        obstacle_material='Soft blue, teal and lavender solid fills with diffuse shading and fine contours; no specular highlight',
        legend_layout='Two vertical legends in unused upper corners of the axes; no external legend strip or bottom note',
        legend_anchor_height=.94,
        line_styles=dict(agents='Solid', reference='Black dashed', obstacle_motion='Dashed'),
        scene_fit_extent=[.90,.93],
        scene_center=[.535,.515],
        endpoint_markers=dict(start='Open circle', end='Open diamond',
                              times_s=[float(time[0]),float(time[-1])],
                              scope='Four agents and reference', in_legend=False),
        obstacle_snapshots=details,
        snapshot_rule='Nearest recorded encounter while the obstacle is present, separately for each obstacle',
        motion_range_rule='Observed extrema of each moving obstacle center during 0--240 s',
        geometry='Actual spherical occupied sets; coordinates and radii unaltered; different display scales for the coordinate axes',
        hidden_trajectory_samples=occlusion_counts,
        visibility='Orthographic sphere depth cue: occluded paths remain at 16 percent opacity; every trajectory sample retained in the input CSV',
        canvas_inches=[FIGURE_SIZE[0], FIGURE_SIZE[0]],
        displayed_content='Four agent trajectories, reference, 33 obstacles and eight motion ranges')


def comparison():
    shared_keys = ('time', 'reference_position', 'reference_velocity', 'desired_position',
                   'disturbance', 'obstacle_center', 'obstacle_present')
    data = representative_arrays((*shared_keys, 'position_error'))
    time = data['time']
    methods = [('Proposed', data)]
    for method, label in [('lin_ddr_mpc', 'DDR-MPC'), ('yan_clf_ecbf_qp', 'CLF--ECBF'),
                          ('jankovic_pcca', 'PCCA')]:
        other = representative_arrays((*shared_keys, 'position_error'), method)
        for key in shared_keys:
            np.testing.assert_allclose(other[key], data[key], rtol=0, atol=1e-10,
                                       err_msg=f'unmatched {method}: {key}')
        methods.append((label, other))
    frames, details = [], {}
    for label, values in methods:
        error = np.linalg.norm(values['position_error'], axis=-1).max(axis=1)
        frames.append(pd.DataFrame(dict(time=time, method=label, value=error,
                                        lower=0.0, upper=0.5)))
        bad = np.flatnonzero(error > 0.5)
        index = int(bad[-1] + 1) if len(bad) else 0
        settled = float(time[index]) if index < len(time) and time[-1] - time[index] >= 10 else None
        details[label] = dict(maximum_error_m=float(error.max()), empirical_settling_time_s=settled)
    frame = pd.concat(frames, ignore_index=True)
    line_styles = ('-', '--', '-.', ':')
    figure = comfort_band_timeseries.plot(frame, x_label='Time (s)',
        y_label=r'Maximum position error $\max_{i\in\mathcal{V}}\|e_i\|$ (m)',
        show_band=False, line_styles=line_styles)
    axis = figure.axes[0]
    axis.set_ylim(-0.008, 3.2)
    assert len(axis.collections) == 0 and len(axis.lines) == len(methods)
    assert len(axis.get_legend().get_texts()) == len(methods)
    recorded_time_ticks(axis, time, major_step=40)
    figure.tight_layout()
    figure.canvas.draw()
    legend_box = axis.get_legend().get_window_extent(figure.canvas.get_renderer())
    legend_fraction = legend_box.transformed(axis.transAxes.inverted()).y0
    bottom, top = axis.get_ylim()
    peak = float(frame['value'].max())
    if peak >= bottom + legend_fraction * (top - bottom):
        top = bottom + 1.05 * (peak - bottom) / legend_fraction
        axis.set_ylim(top=top)
    legend_clearance = bottom + legend_fraction * (top - bottom) - peak
    return figure, frame, dict(template='comfort-band', methods=details, unit='m',
                               band_shown=False, y_axis_upper_limit_m=top,
                               y_axis_label=figure.axes[0].get_ylabel(),
                               legend_clearance_above_peak_m=legend_clearance,
                               method_styles={label: dict(color=style_for(i)['color'], linestyle=line_styles[i])
                                              for i, (label, _) in enumerate(methods)},
                               matched_signals=list(shared_keys), time_range_s=[float(time[0]),float(time[-1])])


def safety():
    from matplotlib.ticker import MultipleLocator
    from paper_experiment_plots.templates.grouped_bar_line import BAR_COLORS

    data = representative_arrays(('time', 'position', 'obstacle_center', 'obstacle_present',
                                  'min_obstacle_clearance', 'min_agent_clearance'))
    mask = data['time'] <= DISPLAY_END + 1e-9
    data = {key: value[mask] for key, value in data.items()}
    config = json.loads(representative_file(filename='configuration.json').read_text(encoding='utf-8-sig'))
    radius = float(config['config']['agent_radius'])
    radii = np.array([o['radius_m'] for o in config['obstacles']])
    clearances = np.linalg.norm(data['position'][:, :, None, :] - data['obstacle_center'][:, None, :, :], axis=-1)
    clearances -= radius + radii[None, None, :]
    clearances = np.where(data['obstacle_present'][:, None, :].astype(bool), clearances, np.inf)
    nearest = clearances.min(axis=2)
    pairs = np.linalg.norm(data['position'][:, :, None, :] - data['position'][:, None, :, :], axis=-1)
    n_agents = data['position'].shape[1]
    pairs[:, np.arange(n_agents), np.arange(n_agents)] = np.inf
    pair_min = pairs.min(axis=(1, 2)) - 2 * radius
    np.testing.assert_allclose(nearest.min(axis=1), data['min_obstacle_clearance'], rtol=0, atol=1e-10)
    np.testing.assert_allclose(pair_min, data['min_agent_clearance'], rtol=0, atol=1e-10)
    if not np.isfinite(nearest).all() or not np.isfinite(pair_min).all():
        raise ValueError('Figure 4 requires finite obstacle and interagent clearances.')
    frame = pd.concat([pd.DataFrame(dict(time=data['time'], method=f'Agent {i+1}',
                                       value=nearest[:, i], secondary=pair_min)) for i in range(n_agents)], ignore_index=True)
    legend_labels = {f'Agent {i+1}': rf'$g_{{{i+1}o}}$' for i in range(n_agents)}
    pair_legend_label = r'$g_{a}$'
    pair_color = BAR_COLORS[1]
    line_colors = tuple('#7754B2' if i == 0 else style_for(i)['color'] for i in range(n_agents))
    line_styles = ('--', '-.', ':', (0, (6, 2, 1, 2, 1, 2)))
    figure = dual_axis_timeseries.plot(frame, x_label='Time (s)', y_label=r'Obstacle clearance $g_{io}$ (m)',
        secondary_label=r'Agent clearance $g_{a}$ (m)', secondary_legend_label=pair_legend_label,
        secondary_color=pair_color, legend_labels=legend_labels,
        secondary_linestyle='-', line_styles=line_styles, line_colors=line_colors,
        show_regimes=False, allow_negative=True)
    for axis, step in zip(figure.axes, (2.5, 0.5), strict=True):
        axis.yaxis.set_major_locator(MultipleLocator(step))
        axis.set_ylim(bottom=min(-step, axis.get_ylim()[0]))
    assert all(len(axis.collections) == 0 for axis in figure.axes)
    assert len(figure.axes[0].get_legend().get_texts()) == n_agents + 1
    recorded_time_ticks(figure.axes[0], data['time'], major_step=40)
    return figure, frame, dict(template='dual-axis', per_agent_minimum_obstacle_clearance_m=nearest.min(axis=0).tolist(),
        minimum_pair_net_clearance_m=float(pair_min.min()), minimum_pair_center_distance_m=float(pair_min.min()+2*radius),
        geometry='Three dimensional net clearance; all present obstacles; diagonal agent pairs excluded',
        legend_labels=legend_labels, pair_legend_label=pair_legend_label, pair_curve_color=pair_color,
        obstacle_curve_colors=list(line_colors), y_axis_labels=[axis.get_ylabel() for axis in figure.axes],
        obstacle_line_styles=['dashed', 'dashdot', 'dotted', 'dashdotdot'], pair_line_style='solid',
        regime_shading=False, y_axis_lower_limits_m=[axis.get_ylim()[0] for axis in figure.axes],
        y_axis_tick_intervals_m=[2.5, 0.5])


def learning():
    data = representative_arrays(('time', 'taes_learning_end_time', 'evaluation_weights_after_update',
                                  'taes_weights_after_update'))
    # Post-step weights belong to the interval end, not the time at its beginning.
    # The final terminal record repeats the last completed update; compare explicitly.
    np.testing.assert_allclose(data['taes_learning_end_time'][:-1], data['time'][1:], rtol=0, atol=1e-10)
    for key in ('evaluation_weights_after_update', 'taes_weights_after_update'):
        np.testing.assert_array_equal(data[key][-1], data[key][-2])
    mask = data['time'][1:] <= DISPLAY_END + 1e-9
    time = data['time'][1:][mask]
    frames = []
    for label, key in [('Evaluation', 'evaluation_weights_after_update'), ('Policy', 'taes_weights_after_update')]:
        norms = np.linalg.norm(data[key][:-1][mask], axis=-1)
        assert norms.shape == (len(time), 4)
        for agent in range(4):
            frames.append(pd.DataFrame(dict(time=time, panel=label, method=f'Agent {agent+1}',
                                            value=norms[:, agent])))
    frame = pd.concat(frames, ignore_index=True)
    figure = stacked_timeseries(frame, panels=('Evaluation', 'Policy'),
        y_labels=(r'Evaluation $\|W_i\|$', r'Policy $\|\hat W_i\|$'), x_label='Time (s)',
        line_styles=('-', '--', '-.', ':'),
        legend_labels={'Evaluation': [rf'$W_{i}$' for i in range(1, 5)],
                       'Policy': [rf'$\hat W_{i}$' for i in range(1, 5)]})
    recorded_time_ticks(figure.axes[-1], time, major_step=40)
    figure.axes[-1].set(xlim=(0, DISPLAY_END), xticks=np.arange(0, DISPLAY_END+1e-9, 40))
    for axis in figure.axes:
        time_window_inset(axis, 20.0, 30.0)
    assert all(len(axis.lines) == 4 and not axis.get_title() for axis in figure.axes)
    assert figure.axes[0].get_shared_x_axes().joined(*figure.axes)
    np.testing.assert_array_equal(figure.axes[0].get_ylim(), figure.axes[1].get_ylim())
    return figure, frame, dict(template='measurement-panels/stacked-timeseries',
        panels=['Evaluation', 'Policy'], agents_per_panel=4, shared_x_axis=True,
        y_axis_labels=[axis.get_ylabel() for axis in figure.axes],
        shared_y_limits=list(figure.axes[0].get_ylim()), upper_x_ticks_without_labels=True,
        inset_window_s=[20, 30], inset_samples_per_curve=501,
        inset_arrows='Black, from left of each inset y-axis midpoint to below the original 20--30 s curves',
        display_time_range_s=[0, DISPLAY_END],
        legends='One row at the upper center inside each panel', canvas_inches=list(FIGURE_SIZE),
        agent_line_styles=['solid', 'dashed', 'dashdot', 'dotted'],
        agent_draw_order='Agent 1 (blue solid) below Agents 2, 3, and 4 in both main plots and insets',
        legend_symbols={'Evaluation': ['W_1', 'W_2', 'W_3', 'W_4'],
                        'Policy': ['hat W_1', 'hat W_2', 'hat W_3', 'hat W_4']},
        time_range_s=[float(time[0]), float(time[-1])],
        terminal_duplicate_removed=True, end_time_alignment_checked=True,
        weight_reference='Recorded post-update weights, not ideal-weight errors')


def timing():
    frame = pd.DataFrame(summarize(WINDOW_STATS))
    figure = single_series_bars(frame['n_agents'].tolist(), frame['mean_ms'].to_numpy(),
        x_label=r'Number of agents $N$', y_label='Mean cycle time (ms)',
        line_values=frame['maximum_ms'].to_numpy(), secondary_label='Maximum cycle time (ms)')
    return figure, frame, {}


BUILDERS = {2: formation, 3: comparison, 4: safety, 5: learning, 6: timing}



def main():
    global WINDOW_STATS, REPRESENTATIVE_RUNS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figure', choices=['all', *map(str, BUILDERS)], default='all')
    parser.add_argument('--output', type=Path, default=Path('results/figures'))
    parser.add_argument('--team-runs', type=Path, default=WINDOW_STATS,
                        help='Use recorded or freshly generated team-size data for Figure 6')
    parser.add_argument('--representative-runs', type=Path, default=REPRESENTATIVE_RUNS,
                        help='Performance suite directory for Figures 2–5')
    args = parser.parse_args()
    WINDOW_STATS = args.team_runs
    REPRESENTATIVE_RUNS = args.representative_runs
    if args.figure != '6' and not REPRESENTATIVE_RUNS.is_dir():
        parser.error(f'Performance results directory not found: {REPRESENTATIVE_RUNS}. Generate it with '
                     f'python run_suite.py table-II --output "{REPRESENTATIVE_RUNS}".')
    if args.figure in ('all', '6') and not WINDOW_STATS.is_dir():
        parser.error(f'Team timing directory not found: {WINDOW_STATS}. Generate it with '
                     f'python run_suite.py team-timing --output "{WINDOW_STATS}". To reuse the nine main runs, '
                     'add --performance-runs followed by the completed performance suite directory.')
    args.output.mkdir(parents=True, exist_ok=True)
    for number in BUILDERS if args.figure == 'all' else [int(args.figure)]:
        figure, frame, _ = BUILDERS[number]()
        if number == 5:
            figure.tight_layout(h_pad=0.6)
        elif number != 2:
            figure.tight_layout()
        stem = f'Fig.{number}'
        frame.to_csv(args.output / (stem+'.csv'), index=False, float_format='%.17g')
        save_figure(figure, args.output, stem, formats=('pdf','svg','png'), dpi=600, overwrite=True, bbox_inches=paper_figure_bounds(figure))
        plt.close(figure)
        print(f'{stem}: {len(frame)} plotted rows', flush=True)

if __name__ == '__main__':
    main()
