"""Scientific panels sharing the existing IEEE/LaTeX template style.

Use this extension when measurements do not have the shared band, secondary
signal, or exactly two groups required by the four original templates.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from ..common import (
    FIGURE_SIZE, PlotDataError, configure_style, literal_text, numeric_frame,
    require_columns, style_for, validate_rectangular_series,
)


def panel_figure(nrows=1, ncols=1, *, legend_height=0.0, text_engine="latex"):
    """Keep the original panel size and typography when composing panels."""
    if nrows < 1 or ncols < 1 or legend_height < 0:
        raise PlotDataError("panel counts must be positive and legend height nonnegative")
    configure_style(text_engine=text_engine)
    figure, axes = plt.subplots(
        nrows, ncols, squeeze=False,
        figsize=(FIGURE_SIZE[0] * ncols,
                 FIGURE_SIZE[1] * nrows + legend_height),
    )
    for axis in axes.flat:
        axis.grid(False)
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_color("#1A1A1A")
            spine.set_linewidth(0.8)
    return figure, axes


def single_axis_timeseries(frame, *, x_label, y_label, text_engine="latex"):
    """Plot nonnegative measurements without an auxiliary signal or interval."""
    require_columns(frame, ("time", "method", "value"))
    data = numeric_frame(frame, ("time", "value"))
    data["method"] = data["method"].astype(str)
    times, methods = validate_rectangular_series(data)
    if bool((data["value"] < 0).any()):
        raise PlotDataError("measurement values must be nonnegative")
    figure, axes = panel_figure(text_engine=text_engine)
    axis = axes[0, 0]
    for index, method in enumerate(methods):
        subset = data[data["method"] == method].sort_values("time")
        style = style_for(index)
        axis.plot(subset["time"], subset["value"], color=style["color"],
                  linestyle=style["linestyle"], linewidth=0.90 if index == 0 else 0.75,
                  label=literal_text(method, text_engine=text_engine),
                  zorder=20 if index == 0 else 10)
    measurement_time_axis(axis, times)
    axis.set(xlabel=x_label, ylabel=y_label,
             ylim=(0, max(1.0, 1.25 * float(data["value"].max()))))
    compact_legend(axis, loc="upper center", ncol=min(3, len(methods)),
                   handletextpad=0.4, columnspacing=0.8)
    return figure


def stacked_timeseries(frame, *, panels, y_labels, x_label, line_styles=None,
                       legend_labels=None, text_engine="latex"):
    """Stack aligned measurements within one unchanged single-column canvas."""
    from matplotlib.ticker import MaxNLocator

    require_columns(frame, ("time", "panel", "method", "value"))
    data = numeric_frame(frame, ("time", "value"))
    if len(panels) != len(y_labels) or len(panels) < 2:
        raise PlotDataError("each stacked panel requires one axis label")
    if set(data["panel"]) != set(panels) or bool((data["value"] < 0).any()):
        raise PlotDataError("panels must match the nonnegative measurement series")
    configure_style(text_engine=text_engine)
    figure, axes = plt.subplots(len(panels), 1, sharex=True, figsize=FIGURE_SIZE)
    shared_upper = max(1.0, 1.40 * float(data["value"].max()))
    shared_time, shared_methods = None, None
    for axis, panel, y_label in zip(axes, panels, y_labels, strict=True):
        subset = data[data["panel"] == panel].copy()
        subset["method"] = subset["method"].astype(str)
        times, methods = validate_rectangular_series(subset)
        if line_styles is not None and len(line_styles) != len(methods):
            raise PlotDataError("one line style is required for each measurement series")
        if legend_labels is not None and (panel not in legend_labels
                                          or len(legend_labels[panel]) != len(methods)):
            raise PlotDataError("each panel requires one legend label per series")
        if shared_time is None:
            shared_time, shared_methods = np.asarray(times), methods
        elif not np.array_equal(times, shared_time) or methods != shared_methods:
            raise PlotDataError("stacked panels must have matching times and series")
        for index, method in enumerate(methods):
            series = subset[subset["method"] == method].sort_values("time")
            style = style_for(index)
            axis.plot(series["time"], series["value"], color=style["color"],
                      linestyle=style["linestyle"] if line_styles is None else line_styles[index],
                      linewidth=0.90 if index == 0 else 0.75,
                      label=(literal_text(method, text_engine=text_engine) if legend_labels is None
                             else legend_labels[panel][index]),
                      zorder=10+index)
        axis.set(ylabel=y_label, ylim=(0, shared_upper))
        axis.yaxis.set_major_locator(MaxNLocator(nbins=3))
        axis.grid(False)
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_color("#1A1A1A")
            spine.set_linewidth(0.8)
        compact_legend(axis, loc="upper center", bbox_to_anchor=(0.5, 1.0),
                       ncol=len(methods), borderaxespad=0.3, handlelength=1.4,
                       handletextpad=0.4, columnspacing=0.8)
    for axis in axes[:-1]:
        axis.tick_params(axis="x", which="both", bottom=True, top=False, labelbottom=False)
        axis.set_xlabel("")
    measurement_time_axis(axes[-1], shared_time)
    axes[-1].set_xlabel(x_label)
    figure.align_ylabels(axes)
    return figure


def time_window_inset(axis, start, stop, *, bounds=(0.44, 0.18, 0.45, 0.34)):
    """Magnify recorded curves and point back to their original time interval."""
    from matplotlib.patches import Rectangle

    if start >= stop or not axis.lines:
        raise PlotDataError("the inset requires a nonempty time interval and plotted curves")
    series = []
    for line in axis.lines:
        time = np.asarray(line.get_xdata(), dtype=float)
        values = np.asarray(line.get_ydata(), dtype=float)
        selected = (time >= start - 1e-9) & (time <= stop + 1e-9)
        if selected.sum() < 2:
            raise PlotDataError("each inset curve requires at least two recorded samples")
        series.append((line, time[selected], values[selected]))
    values = np.concatenate([item[2] for item in series])
    padding = max(float(np.ptp(values)) * 0.12, 1e-6)
    low, high = float(values.min()) - padding, float(values.max()) + padding
    inset = axis.inset_axes(bounds)
    inset.set_in_layout(False)
    for line, time, values in series:
        inset.plot(time, values, color=line.get_color(), linestyle=line.get_linestyle(),
                   linewidth=line.get_linewidth(), zorder=line.get_zorder())
    inset.set(xlim=(start, stop), ylim=(low, high), xticks=[start, (start+stop)/2, stop])
    first_tick, last_tick = np.ceil(low), np.floor(high)
    if first_tick < last_tick:
        inset.set_yticks([first_tick, last_tick])
    else:
        inset.set_yticks([low + (high-low)/4, high - (high-low)/4])
    inset.tick_params(axis="both", labelsize=6.5, length=2.0, width=0.6, pad=1.0)
    inset.grid(False)
    for spine in inset.spines.values():
        spine.set_color("#1A1A1A")
        spine.set_linewidth(0.6)
    axis.add_patch(Rectangle((start, low), stop-start, high-low, fill=False,
                            edgecolor="#687582", linewidth=0.6, linestyle="--", zorder=25))
    target_y = low - 0.025 * np.ptp(axis.get_ylim())
    axis.annotate("", xy=((start+stop)/2, target_y), xycoords="data",
                  xytext=(bounds[0]-0.055, bounds[1]+bounds[3]/2), textcoords="axes fraction",
                  arrowprops=dict(arrowstyle="-|>", color="#000000", linewidth=0.85,
                                  capstyle="projecting", joinstyle="miter",
                                  mutation_scale=9, shrinkA=0, shrinkB=0), zorder=26)
    return inset


def single_series_bars(categories, values, *, x_label, y_label, line_values=None,
                       secondary_label=None, text_engine="latex"):
    """Compare one bar series, optionally with a matched line on the right axis."""
    from .grouped_bar_line import BAR_ALPHAS, BAR_COLORS, LINE_COLORS

    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or len(categories) != len(values):
        raise PlotDataError("categories and values must have the same nonzero length")
    if not np.isfinite(values).all() or (values < 0).any():
        raise PlotDataError("bar values must be finite and nonnegative")
    figure, axes = panel_figure(text_engine=text_engine)
    axis = axes[0, 0]
    positions = np.arange(len(values))
    bars = axis.bar(positions, values, width=0.58, color=BAR_COLORS[1],
                    alpha=BAR_ALPHAS[1], edgecolor="#1A1A1A", linewidth=0.6)
    axis.set_xticks(positions, [literal_text(value, text_engine=text_engine)
                               for value in categories])
    axis.set(xlabel=x_label, ylabel=y_label, ylim=(0, max(1.0, 1.18 * values.max())))
    axis.bar_label(bars, fmt="%.2f", padding=3, fontsize=7.5)
    if line_values is not None:
        line_values = np.asarray(line_values, dtype=float)
        if line_values.shape != values.shape or not secondary_label:
            raise PlotDataError("the secondary series needs matching categories and an axis label")
        if not np.isfinite(line_values).all() or (line_values < 0).any():
            raise PlotDataError("line values must be finite and nonnegative")
        line_axis = axis.twinx()
        color = LINE_COLORS[0]
        (line,) = line_axis.plot(positions, line_values, color=color, linestyle="--",
            linewidth=1.2, marker="o", markersize=5.0, markerfacecolor="#FFFFFF",
            markeredgecolor=color, markeredgewidth=1.2, zorder=6)
        line_axis.set(ylabel=secondary_label, ylim=(0, max(1.0, 2.05 * line_values.max())))
        line_axis.grid(False)
        for spine in line_axis.spines.values():
            spine.set_visible(True)
            spine.set_color("#1A1A1A")
            spine.set_linewidth(0.8)
        axis.set_ylim(0, max(1.0, 1.25 * values.max()))
        legend = axis.legend([bars[0], line], ["Mean", "Maximum"],
            loc="upper center", bbox_to_anchor=(0.5, 0.99), frameon=True,
            fancybox=False, framealpha=0.95, edgecolor="#1A1A1A", fontsize=7.0,
            ncol=2, handletextpad=0.4, columnspacing=0.8)
        legend.get_frame().set_linewidth(0.4)
    return figure


def trajectory_figure(*, square=False, text_engine="latex"):
    """Provide one spatial trajectory panel with the same paper typography."""
    configure_style(text_engine=text_engine)
    size = (FIGURE_SIZE[0], FIGURE_SIZE[0]) if square else FIGURE_SIZE
    figure = plt.figure(figsize=size)
    axis = figure.add_subplot(111, projection='3d', computed_zorder=not square)
    axis.grid(square)
    for coordinate in (axis.xaxis, axis.yaxis, axis.zaxis):
        coordinate.pane.fill = square
        coordinate.pane.set_facecolor('#F5F8FA')
        coordinate.pane.set_edgecolor('#D0D0D0')
        coordinate.line.set_color('#1A1A1A')
        coordinate.line.set_linewidth(0.8)
        coordinate.set_tick_params(labelsize=7.5, pad=0)
        if square:
            coordinate._axinfo['grid'].update(color='#DDE3E8', linewidth=0.35)
    if square:
        axis.set_position([0.015, 0.075, 0.90, 0.84])
        axis.set_proj_type('ortho')
    return figure, axis


def shaded_obstacle_spheres(axis, centers, radii, colors, *, floor_z):
    """Light true spherical occupied sets using vector polygon faces only."""
    from matplotlib.colors import to_rgb
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    longitude = np.linspace(0, 2 * np.pi, 41)
    latitude = np.linspace(-np.pi / 2, np.pi / 2, 25)
    lon, lat = np.meshgrid(longitude, latitude)
    unit = np.stack((np.cos(lat) * np.cos(lon),
                     np.cos(lat) * np.sin(lon), np.sin(lat)), axis=-1)
    faces = np.stack((unit[:-1, :-1], unit[:-1, 1:],
                      unit[1:, 1:], unit[1:, :-1]), axis=-2).reshape(-1, 4, 3)
    normals = faces.mean(axis=1)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    light = np.array([0.45, -0.65, 0.90])
    light /= np.linalg.norm(light)
    diffuse = np.maximum(normals @ light, 0)
    sheen = np.maximum(normals @ light, 0) ** 28
    polygons, shades, shadows = [], [], []
    theta = np.linspace(0, 2 * np.pi, 49)
    for center, radius, color in zip(centers, radii, colors, strict=True):
        polygons.append(center + radius * faces)
        base = np.array(to_rgb(color))
        shade = base * (0.80 + 0.20 * diffuse[:, None]) + 0.22 * sheen[:, None]
        shades.append(np.clip(shade, 0, 1))
        # Soft floor projections convey height without altering occupied geometry.
        for scale in (1.15, 0.90, 0.65):
            disk = np.column_stack((center[0] + radius * scale * np.cos(theta),
                                    center[1] + radius * scale * np.sin(theta),
                                    np.full_like(theta, floor_z)))
            shadows.append(disk)
    shadow = Poly3DCollection(shadows, facecolors=(0.28, 0.35, 0.41, 0.035),
                              edgecolors='none', rasterized=False, zorder=1)
    axis.add_collection3d(shadow)
    surface = Poly3DCollection(np.concatenate(polygons),
                               facecolors=np.concatenate(shades),
                               edgecolors=np.concatenate(shades), linewidths=0.025,
                               antialiased=False, rasterized=False, zorder=3)
    axis.add_collection3d(surface)
    return surface


def sphere_occlusion_mask(axis, points, centers, radii):
    """Find points hidden by spheres in an orthographic, unequally scaled view."""
    ranges = np.array([np.ptp(axis.get_xlim()), np.ptp(axis.get_ylim()), np.ptp(axis.get_zlim())])
    azimuth, elevation = np.deg2rad([axis.azim, axis.elev])
    direction = np.array([np.cos(elevation) * np.cos(azimuth),
                          np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
    direction *= ranges / np.asarray(axis.get_box_aspect())
    direction /= np.linalg.norm(direction)
    hidden = np.zeros(len(points), dtype=bool)
    for center, radius in zip(centers, radii, strict=True):
        offset = center - points
        along = offset @ direction
        perpendicular_squared = np.maximum(np.sum(offset**2, axis=1) - along**2, 0)
        discriminant = radius**2 - perpendicular_squared
        intersects = discriminant > 0
        hidden |= intersects & (along + np.sqrt(np.maximum(discriminant, 0)) > 1e-9)
    return hidden


class ProjectedTrajectoryScene:
    """An open scientific 3D scene rendered entirely as vector collections.

    Projection and depth sorting adapt Nicolas P. Rougier's matplotlib-3d
    examples (BSD-2-Clause). See third_party/rougier_matplotlib_3d/README.md.
    Axis scaling applies equally to paths, obstacle centers and sphere meshes.
    """

    def __init__(self, *, elevation=35, azimuth=-38, length=1.10, height=.60,
                 text_engine="latex"):
        from ..third_party.rougier_matplotlib_3d.geometry import transform

        configure_style(text_engine=text_engine)
        self.figure = plt.figure(figsize=(FIGURE_SIZE[0], FIGURE_SIZE[0]))
        self.axis = self.figure.add_axes([0, 0, 1, 1], aspect="equal")
        self.axis.set(xlim=(0, 1), ylim=(0, 1))
        self.axis.axis("off")
        self.bounds = np.array([[-4, 202], [-6.5, 6.5], [2, 8.8]])
        self.azimuth = azimuth
        self.scale = np.array([length, 1.0, height]) / np.ptp(self.bounds, axis=1)
        a, e = np.deg2rad([azimuth, elevation])
        self.rotation = np.array([
            [-np.sin(a), np.cos(a), 0],
            [-np.sin(e)*np.cos(a), -np.sin(e)*np.sin(a), np.cos(e)],
            [np.cos(e)*np.cos(a), np.cos(e)*np.sin(a), np.sin(e)],
        ])
        matrix = np.eye(4)
        matrix[:3, :3] = self.rotation @ np.diag(self.scale)
        matrix[:3, 3] = -matrix[:3, :3] @ self.bounds.mean(axis=1)
        self.matrix = matrix
        self.transform = transform
        # Include all coordinate-box corners, but draw only the floor and axes.
        corners = np.array(np.meshgrid(*self.bounds)).T.reshape(-1, 3)
        projected = transform(corners, matrix)
        extent = np.ptp(projected[:, :2], axis=0)
        self.zoom = min(0.84 / extent[0], 0.735 / extent[1])
        self.offset = np.array([0.51, 0.485]) - self.zoom * projected[:, :2].mean(axis=0)
        self.camera_direction = self.rotation[2] / self.scale
        self.camera_direction /= np.linalg.norm(self.camera_direction)

    def fit(self, points, centers, radii):
        """Fit the displayed geometry and coordinate frame inside the square."""
        lo, hi = self.bounds[:, 0], self.bounds[:, 1]
        frame = np.array(np.meshgrid(*self.bounds)).T.reshape(-1,3)
        directions = np.array(np.meshgrid([-1,1],[-1,1],[-1,1])).T.reshape(-1,3)
        corners = (centers[:,None,:] + radii[:,None,None]*directions).reshape(-1,3)
        geometry = np.concatenate((np.asarray(points).reshape(-1,3), corners, frame))
        p = self.transform(geometry, self.matrix)[:, :2]
        extent = np.ptp(p, axis=0)
        # Fit the scene without reserving external strips for legends or notes.
        # The remaining margins accommodate the coordinate labels.
        self.zoom = min(.90 / extent[0], .93 / extent[1])
        self.offset = np.array([.535,.515]) - self.zoom * (p.min(axis=0)+p.max(axis=0))/2

    def project(self, points):
        p = self.transform(np.asarray(points), self.matrix)
        p[..., :2] = p[..., :2] * self.zoom + self.offset
        return p

    def line(self, points, **kwargs):
        p = self.project(points)
        return self.axis.plot(p[..., 0], p[..., 1], **kwargs)

    def frame(self):
        from matplotlib.collections import PolyCollection

        lo, hi = self.bounds[:, 0], self.bounds[:, 1]
        floor = np.array([[lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]],
                          [hi[0], hi[1], lo[2]], [lo[0], hi[1], lo[2]]])
        self.axis.add_collection(PolyCollection([self.project(floor)[:, :2]],
            facecolors="#F4F7F9", edgecolors="#CDD6DD", linewidths=0.4, zorder=0))
        # Light back planes give a familiar spatial coordinate frame without
        # enclosing the trajectories in a heavy wire box.
        back_x = lo[0] if np.cos(np.deg2rad(self.azimuth)) > 0 else hi[0]
        back_y = hi[1] if np.sin(np.deg2rad(self.azimuth)) < 0 else lo[1]
        walls = [np.array([[lo[0],back_y,lo[2]], [hi[0],back_y,lo[2]],
                           [hi[0],back_y,hi[2]], [lo[0],back_y,hi[2]]]),
                 np.array([[back_x,lo[1],lo[2]], [back_x,hi[1],lo[2]],
                           [back_x,hi[1],hi[2]], [back_x,lo[1],hi[2]]])]
        self.axis.add_collection(PolyCollection([self.project(w)[:,:2] for w in walls],
            facecolors=["#F8FAFC", "#FBFCFD"], edgecolors="#D9E1E7", linewidths=.35, zorder=-.1))
        for z in (2,4,6,8):
            self.line([[lo[0],back_y,z],[hi[0],back_y,z]], color="#E0E6EB", linewidth=.28, zorder=0)
            self.line([[back_x,lo[1],z],[back_x,hi[1],z]], color="#E0E6EB", linewidth=.28, zorder=0)
        for x in (0, 50, 100, 150, 200):
            self.line([[x, lo[1], lo[2]], [x, hi[1], lo[2]]],
                      color="#D4DEE5", linewidth=0.32, zorder=0.1)
        for y in (-5, 0, 5):
            self.line([[lo[0], y, lo[2]], [hi[0], y, lo[2]]],
                      color="#D4DEE5", linewidth=0.32, zorder=0.1)
        front_x = hi[0] if back_x == lo[0] else lo[0]
        front_y = hi[1] if back_y == lo[1] else lo[1]
        left = floor[np.argmin(self.project(floor)[:,0])]
        axes = [
            (0, [lo[0], front_y, lo[2]], [hi[0], front_y, lo[2]],
             [0, 50, 100, 150, 200], (0, -7), (0, -20), r"$x$ (m)"),
            (1, [front_x, lo[1], lo[2]], [front_x, hi[1], lo[2]],
             [-5, 0, 5], (0, -7), (2, -20), r"$y$ (m)"),
            (2, left, [left[0],left[1],hi[2]],
             [2, 4, 6, 8], (-7, 0), (-16, 0), r"$z$ (m)"),
        ]
        for coordinate, start, end, ticks, offset, label_offset, label in axes:
            self.line([start, end], color="#4B5965", linewidth=0.65, zorder=1)
            for value in ticks:
                point = np.array(start, dtype=float)
                point[coordinate] = value
                p = self.project(point)[:2]
                vector = np.asarray(offset) / np.linalg.norm(offset) * 0.005
                self.axis.plot([p[0], p[0]+vector[0]], [p[1], p[1]+vector[1]],
                               color="#4B5965", linewidth=0.6, zorder=1)
                self.axis.annotate(str(value), p, xytext=offset, textcoords="offset points",
                                   ha="center", va="center", fontsize=7.5, color="#253746")
            midpoint = self.project((np.asarray(start) + end) / 2)[:2]
            self.axis.annotate(label, midpoint, xytext=label_offset,
                               textcoords="offset points", ha="center", va="center",
                               fontsize=8, color="#253746",
                               rotation=90 if coordinate == 2 else 0)

    def obstacles(self, centers, radii, colors):
        from matplotlib.collections import PolyCollection
        from matplotlib.colors import to_rgb
        from ..third_party.rougier_matplotlib_3d.geometry import sphere, lighting

        vertices, indices = sphere(slices=64, stacks=40)
        faces = vertices[indices]
        area = np.linalg.norm(np.cross(faces[:, 1]-faces[:, 0],
                                      faces[:, 2]-faces[:, 0]), axis=1)
        faces = faces[area > 1e-12]
        # Keep the base hue and solid appearance under diffuse illumination;
        # avoid dark grey shadows and concentrated specular highlights.
        diffuse = lighting(faces @ self.rotation.T, direction=(-3,5,8),
            ambient_color=np.zeros(3), ambient_strength=0,
            diffuse_color=np.ones(3), diffuse_strength=1,
            specular_color=np.zeros(3), shininess=0)
        white_mix = .04 + .22 * diffuse
        polygons, shades = [], []
        for center, radius, color in zip(centers, radii, colors, strict=True):
            base = np.array(to_rgb(color))
            lit = (1-white_mix) * base + white_mix
            p = self.project(center + radius * faces)
            polygons.append(p)
            shades.append(lit)
        p, shades = np.concatenate(polygons), np.concatenate(shades)
        # Opaque closed spheres need only front faces. This is the Mesh
        # example's back-face culling and substantially reduces vector size.
        u, v = p[:,1,:2]-p[:,0,:2], p[:,2,:2]-p[:,0,:2]
        front = u[:,0]*v[:,1]-u[:,1]*v[:,0] > 1e-14
        p, shades = p[front], shades[front]
        # Draw back to front using the camera depth, as in Rougier's Mesh.
        order = np.argsort(p[..., 2].mean(axis=1))
        self.axis.add_collection(PolyCollection(p[order, :, :2],
            facecolors=shades[order], edgecolors=shades[order], linewidths=.035,
            antialiased=False, rasterized=False, zorder=2))
        # The sphere silhouette lies in a plane normal to the physical view
        # ray. Preserve its geometry under the coordinate display scales.
        helper = np.eye(3)[np.argmin(np.abs(self.camera_direction))]
        u = np.cross(self.camera_direction, helper)
        u /= np.linalg.norm(u)
        v = np.cross(self.camera_direction, u)
        angle = np.linspace(0,2*np.pi,129)
        circle = np.cos(angle)[:,None]*u + np.sin(angle)[:,None]*v
        for k,(center,radius,color) in enumerate(zip(centers,radii,colors,strict=True)):
            boundary = center + radius*circle
            others = np.arange(len(centers)) != k
            boundary[~self.visible(boundary,centers[others],radii[others])] = np.nan
            self.line(boundary, color=color, linewidth=.4, alpha=1, zorder=2.05)

    def visible(self, points, centers, radii):
        """Exact ray/sphere visibility in physical coordinates, no raster mask."""
        hidden = np.zeros(len(points), dtype=bool)
        for center, radius in zip(centers, radii, strict=True):
            offset = center - points
            along = offset @ self.camera_direction
            perpendicular = np.maximum(np.sum(offset**2, axis=1) - along**2, 0)
            discriminant = radius**2 - perpendicular
            hidden |= (discriminant > 0) & (along + np.sqrt(np.maximum(discriminant, 0)) > 1e-9)
        return ~hidden


def measurement_time_axis(axis, time):
    """Use recorded sample endpoints, including a terminal sample if present."""
    time = np.asarray(time, dtype=float)
    tolerance = 64 * np.finfo(float).eps * max(1.0, float(np.max(np.abs(time), initial=0.0)))
    if (time.ndim != 1 or len(time) < 2 or not np.isfinite(time).all()
            or np.any(np.diff(time) < -tolerance) or time[-1] <= time[0]):
        raise PlotDataError("measurement times must be finite and nondecreasing")
    axis.set_xlim(float(time[0]), float(time[-1]))
    axis.set_xlabel("Time (s)")


def compact_legend(axis, **kwargs):
    legend = axis.legend(fontsize=6.5, **kwargs)
    legend.get_frame().set_linewidth(0.4)
    return legend


def recorded_time_ticks(axis, time, *, major_step=50.0, minor_step=10.0):
    """Adapt the time templates to measurements with an explicit terminal sample."""
    from matplotlib.ticker import MultipleLocator

    measurement_time_axis(axis, time)
    start, stop = axis.get_xlim()
    ticks = np.arange(np.ceil(start / major_step) * major_step,
                      stop + 1e-9, major_step)
    axis.set_xticks(ticks)
    axis.xaxis.set_minor_locator(MultipleLocator(minor_step))
