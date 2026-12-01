"""Locked dual-axis time-series and regime-shading template."""

from __future__ import annotations

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd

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


REQUIRED_COLUMNS = ("time", "method", "value", "secondary")
FRAME_COLOR = "#1A1A1A"
LOW_REGIME_COLOR = "#EBF5FB"
HIGH_REGIME_COLOR = "#EDE7F6"
SECONDARY_COLOR = "#2C4C64"


def example_frame() -> pd.DataFrame:
    """Return a paper-neutral 48-hour, four-method synthetic example."""

    time = np.arange(0.0, 48.0, 0.25)
    phase = np.mod(time, 24.0)
    secondary = np.where((phase >= 5.0) & (phase < 21.0), 0.26, 0.23)
    rows: list[dict[str, float | str]] = []
    for index, method in enumerate(("Method A", "Method B", "Method C", "Method D")):
        increment = 0.08 + 0.012 * index + 0.02 * (secondary > secondary.mean())
        primary = np.cumsum(increment)
        for position, instant in enumerate(time):
            rows.append(
                {
                    "time": instant,
                    "method": method,
                    "value": primary[position],
                    "secondary": secondary[position],
                }
            )
    return pd.DataFrame(rows)


def plot(
    frame: pd.DataFrame,
    *,
    x_label: str = r"Time $t$ (h)",
    y_label: str = r"Cumulative Metric $\tilde J_t$ (unit)",
    secondary_label: str = r"Secondary Signal $c_t$ (unit)",
    secondary_legend_label: str = "Secondary Signal",
    secondary_color: str = SECONDARY_COLOR,
    secondary_linestyle: str = "--",
    legend_labels: dict[str, str] | None = None,
    line_styles: tuple | None = None,
    line_colors: tuple[str, ...] | None = None,
    low_regime_label: str = "Low Regime",
    high_regime_label: str = "High Regime",
    show_regimes: bool = True,
    allow_negative: bool = False,
    title: str | None = None,
    text_engine: str = "latex",
) -> plt.Figure:
    """Render the locked reference dual-axis grammar with caller data and labels."""

    require_columns(frame, REQUIRED_COLUMNS)
    data = numeric_frame(frame, ("time", "value", "secondary"))
    data["method"] = data["method"].astype(str)
    times, methods = validate_rectangular_series(data)
    if legend_labels is not None and set(legend_labels) != set(methods):
        raise PlotDataError("legend labels must match the primary measurement series")
    if line_styles is not None and len(line_styles) != len(methods):
        raise PlotDataError("one line style is required for each primary measurement series")
    if line_colors is not None and len(line_colors) != len(methods):
        raise PlotDataError("one color is required for each primary measurement series")
    secondary = shared_by_time(data, "secondary")
    primary_min = float(data["value"].min())
    secondary_min = float(np.min(secondary))
    if not allow_negative and min(primary_min, secondary_min) < 0.0:
        raise PlotDataError("dual-axis value and secondary columns must be non-negative")

    configure_style(text_engine=text_engine)
    figure, primary_axis = plt.subplots(figsize=FIGURE_SIZE)
    secondary_axis = primary_axis.twinx()
    primary_axis.set_zorder(2)
    secondary_axis.set_zorder(1)
    primary_axis.patch.set_visible(False)

    x = np.asarray(times, dtype=float)
    x_min, x_max, _, minor_step = sampled_horizon(x)
    primary_max = float(data["value"].max())
    secondary_max = float(np.max(secondary))
    primary_axis.set_ylim(min(0.0, primary_min * 1.05), max(primary_max * 1.45, 1.0))
    secondary_axis.set_ylim(min(0.0, secondary_min * 1.05), max(secondary_max * 1.40, 0.048))

    threshold = secondary_min + 0.5 * (secondary_max - secondary_min)
    high_mask = secondary > threshold
    low_mask = ~high_mask
    low_values = np.where(low_mask, secondary, 0.0)
    high_values = np.where(high_mask, secondary, 0.0)

    if show_regimes:
        secondary_axis.fill_between(
            x,
            0.0,
            low_values,
            step="post",
            color=LOW_REGIME_COLOR,
            alpha=0.60,
            edgecolor="none",
            zorder=1,
        )
        secondary_axis.fill_between(
            x,
            0.0,
            high_values,
            step="post",
            color=HIGH_REGIME_COLOR,
            alpha=0.60,
            edgecolor="none",
            zorder=2,
        )
    (secondary_line,) = secondary_axis.plot(
        x,
        secondary,
        color=secondary_color,
        linestyle=secondary_linestyle,
        linewidth=0.85,
        drawstyle="steps-post",
        label=secondary_legend_label,
        zorder=3,
    )
    low_patch = mpatches.Patch(
        facecolor=LOW_REGIME_COLOR,
        alpha=0.85,
        edgecolor=FRAME_COLOR,
        linewidth=0.3,
        label=low_regime_label,
    )
    high_patch = mpatches.Patch(
        facecolor=HIGH_REGIME_COLOR,
        alpha=0.85,
        edgecolor=FRAME_COLOR,
        linewidth=0.3,
        label=high_regime_label,
    )

    method_handles = []
    for index, method in enumerate(methods):
        subset = data[data["method"] == method].sort_values("time")
        style = style_for(index)
        (line,) = primary_axis.plot(
            subset["time"],
            subset["value"],
            color=style["color"] if line_colors is None else line_colors[index],
            linestyle=style["linestyle"] if line_styles is None else line_styles[index],
            linewidth=0.90 if index == 0 else 0.75,
            label=(literal_text(method, text_engine=text_engine) if legend_labels is None
                   else legend_labels[method]),
            zorder=20 if index == 0 else 10,
        )
        method_handles.append(line)

    primary_axis.set_xlabel(x_label, fontweight="normal", fontsize=8.0)
    primary_axis.set_ylabel(y_label, fontweight="normal", fontsize=8.0)
    secondary_axis.set_ylabel(secondary_label, fontweight="normal", fontsize=8.0)
    if title:
        primary_axis.set_title(title, fontweight="normal", fontsize=8.5)
    primary_axis.set_xlim(x_min, x_max)
    primary_axis.set_xticks(np.linspace(x_min, x_max, 9))
    primary_axis.xaxis.set_minor_locator(ticker.MultipleLocator(minor_step))
    secondary_axis.tick_params(axis="y", labelsize=7.5)
    primary_axis.grid(False)
    secondary_axis.grid(False)

    for axis in (primary_axis, secondary_axis):
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.8)
            spine.set_color(FRAME_COLOR)
            spine.set_zorder(30)

    handles = method_handles + [secondary_line]
    if show_regimes:
        handles.extend([low_patch, high_patch])
    legend = primary_axis.legend(
        handles,
        [handle.get_label() for handle in handles],
        loc="upper center",
        frameon=True,
        fancybox=False,
        framealpha=0.95,
        edgecolor=FRAME_COLOR,
        fontsize=6.0,
        ncol=3,
        handletextpad=0.4,
        columnspacing=0.8,
    )
    legend.get_frame().set_linewidth(0.4)
    for label in legend.get_texts():
        label.set_fontweight("normal")

    figure.tight_layout()
    return figure
