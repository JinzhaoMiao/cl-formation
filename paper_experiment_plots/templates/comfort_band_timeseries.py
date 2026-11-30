"""Locked shaded-band multi-method time-series template."""

from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from ..common import (
    FIGURE_SIZE,
    PlotDataError,
    configure_style,
    literal_text,
    numeric_frame,
    require_columns,
    sampled_horizon,
    shared_by_time,
    style_for,
    validate_rectangular_series,
)


REQUIRED_COLUMNS = ("time", "method", "value", "lower", "upper")
BAND_COLOR = "#E2F0D9"
BOUNDARY_COLOR = "#385723"
FRAME_COLOR = "#1A1A1A"


def plot(
    frame: pd.DataFrame,
    *,
    x_label: str = r"Time $t$ (h)",
    y_label: str = r"Response $y_t$ (unit)",
    band_label: str = "Admissible Range",
    show_band: bool = True,
    line_styles: tuple | None = None,
    title: str | None = None,
    text_engine: str = "latex",
) -> plt.Figure:
    """Render the locked reference shaded-band grammar with caller data and labels."""

    require_columns(frame, REQUIRED_COLUMNS)
    data = numeric_frame(frame, ("time", "value", "lower", "upper"))
    data["method"] = data["method"].astype(str)
    times, methods = validate_rectangular_series(data)
    if line_styles is not None and len(line_styles) != len(methods):
        raise PlotDataError("one line style is required for each measurement series")
    lower = shared_by_time(data, "lower")
    upper = shared_by_time(data, "upper")
    if np.any(lower > upper):
        raise PlotDataError("lower must not exceed upper at any time")

    configure_style(text_engine=text_engine)
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    x = np.asarray(times, dtype=float)
    x_min, x_max, major_step, minor_step = sampled_horizon(x)

    extension = major_step / 3.0
    x_extended = np.concatenate(([x_min - extension], x, [x[-1] + extension]))
    lower_extended = np.concatenate(([lower[0]], lower, [lower[-1]]))
    upper_extended = np.concatenate(([upper[0]], upper, [upper[-1]]))
    if show_band:
        axis.fill_between(
            x_extended,
            lower_extended,
            upper_extended,
            color=BAND_COLOR,
            alpha=0.35,
            edgecolor="none",
            zorder=2,
        )
    band_patch = Patch(
        facecolor=BAND_COLOR,
        alpha=0.60,
        edgecolor=FRAME_COLOR,
        linewidth=0.3,
        label=band_label,
    )
    if show_band:
        axis.plot(x, lower, color=BOUNDARY_COLOR, linestyle="--", linewidth=0.70, zorder=3)
        axis.plot(x, upper, color=BOUNDARY_COLOR, linestyle="--", linewidth=0.70, zorder=3)

    method_handles = []
    for index, method in enumerate(methods):
        subset = data[data["method"] == method].sort_values("time")
        style = style_for(index)
        (line,) = axis.plot(
            subset["time"],
            subset["value"],
            color=style["color"],
            linestyle=style["linestyle"] if line_styles is None else line_styles[index],
            linewidth=1.0,
            label=literal_text(method, text_engine=text_engine),
            zorder=5 if index == 0 else 4,
        )
        method_handles.append(line)

    axis.set_xlabel(x_label, fontweight="normal", fontsize=8.0)
    axis.set_ylabel(y_label, fontweight="normal", fontsize=8.0)
    if title:
        axis.set_title(title, fontweight="normal", fontsize=8.5)
    axis.set_xlim(x_min, x_max)
    axis.set_xticks(np.linspace(x_min, x_max, 9))
    axis.xaxis.set_minor_locator(ticker.MultipleLocator(minor_step))

    all_values = np.concatenate(
        (data["value"].to_numpy(dtype=float), lower, upper)
    )
    y_min = float(np.min(all_values))
    y_max = float(np.max(all_values))
    # These asymmetric absolute margins are part of the seven-figure baseline.
    axis.set_ylim(y_min - 0.8, y_max + 5.0)

    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
        spine.set_color(FRAME_COLOR)
        spine.set_zorder(10)
    axis.grid(False)

    handles = method_handles + ([band_patch] if show_band else [])
    legend = axis.legend(
        handles,
        [handle.get_label() for handle in handles],
        loc="upper center",
        frameon=True,
        fancybox=False,
        framealpha=0.95,
        edgecolor=FRAME_COLOR,
        fontsize=6.5,
        ncol=3 if show_band else 2,
    )
    legend.get_frame().set_linewidth(0.4)
    for label in legend.get_texts():
        label.set_fontweight("normal")

    figure.tight_layout()
    return figure
