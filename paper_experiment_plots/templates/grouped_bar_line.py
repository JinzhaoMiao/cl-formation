"""Locked two-group bar and matched line-overlay template."""

from __future__ import annotations

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..common import (
    FIGURE_SIZE,
    PlotDataError,
    configure_style,
    literal_text,
    numeric_frame,
    ordered_values,
    require_columns,
)


REQUIRED_COLUMNS = ("category", "group", "bar_value", "line_value")
FRAME_COLOR = "#1A1A1A"
BAR_COLORS = ("#4DB6AC", "#1565C0")
BAR_ALPHAS = (0.60, 0.92)
LINE_COLORS = ("#E76F51", "#7B1FA2")


def example_frame() -> pd.DataFrame:
    """Return a paper-neutral four-category, two-group synthetic example."""

    categories = ("Method A", "Method B", "Method C", "Method D")
    groups = ("Condition A", "Condition B")
    bar_values = ((2.5, 5.4, 8.6, 3.5), (18.8, 22.0, 21.7, 24.5))
    line_values = ((11.0, 21.0, 31.0, 17.0), (74.0, 86.0, 84.0, 97.0))
    rows: list[dict[str, float | str]] = []
    for group_index, group in enumerate(groups):
        for category_index, category in enumerate(categories):
            rows.append(
                {
                    "category": category,
                    "group": group,
                    "bar_value": bar_values[group_index][category_index],
                    "line_value": line_values[group_index][category_index],
                }
            )
    return pd.DataFrame(rows)


def plot(
    frame: pd.DataFrame,
    *,
    x_label: str | None = None,
    y_label: str = r"Primary Metric $\tilde J$ (unit)",
    secondary_label: str = r"Secondary Metric $\tilde E$ (unit)",
    bar_legend_suffix: str = "Primary Metric",
    line_legend_suffix: str = "Secondary Metric",
    title: str | None = None,
    text_engine: str = "latex",
) -> plt.Figure:
    """Render the locked two-condition combo grammar with caller data and labels."""

    require_columns(frame, REQUIRED_COLUMNS)
    data = numeric_frame(frame, ("bar_value", "line_value"))
    data["category"] = data["category"].astype(str)
    data["group"] = data["group"].astype(str)
    if data.duplicated(["category", "group"]).any():
        raise PlotDataError("each (category, group) pair must occur exactly once")
    categories = ordered_values(data["category"])
    groups = ordered_values(data["group"])
    if len(groups) != 2:
        raise PlotDataError("locked grouped-bar-line style requires exactly two groups")
    expected = {(category, group) for category in categories for group in groups}
    actual = set(data[["category", "group"]].itertuples(index=False, name=None))
    if actual != expected:
        raise PlotDataError("every category must contain both groups")
    if bool((data[["bar_value", "line_value"]] < 0.0).any().any()):
        raise PlotDataError("bar_value and line_value must be non-negative")

    configure_style(text_engine=text_engine)
    figure, bar_axis = plt.subplots(figsize=FIGURE_SIZE)
    line_axis = bar_axis.twinx()
    x = np.arange(len(categories), dtype=float)
    width = 0.36
    positions = (x - width / 2.0, x + width / 2.0)
    group_data: list[pd.DataFrame] = []
    for group in groups:
        group_data.append(
            data[data["group"] == group]
            .set_index("category")
            .loc[categories]
            .reset_index()
        )

    first_bars = bar_axis.bar(
        positions[0],
        group_data[0]["bar_value"].to_numpy(dtype=float),
        width=width,
        color=BAR_COLORS[0],
        edgecolor=FRAME_COLOR,
        linewidth=0.6,
        alpha=BAR_ALPHAS[0],
        hatch="///",
        zorder=3,
    )
    second_bars = bar_axis.bar(
        positions[1],
        group_data[1]["bar_value"].to_numpy(dtype=float),
        width=width,
        color=BAR_COLORS[1],
        edgecolor=FRAME_COLOR,
        linewidth=0.6,
        alpha=BAR_ALPHAS[1],
        zorder=3,
    )
    first_bars[0].set_linewidth(0.9)
    second_bars[0].set_linewidth(0.9)

    (first_line,) = line_axis.plot(
        positions[0],
        group_data[0]["line_value"].to_numpy(dtype=float),
        color=LINE_COLORS[0],
        linestyle="--",
        linewidth=1.2,
        marker="o",
        markersize=5.0,
        markerfacecolor="#FFFFFF",
        markeredgecolor=LINE_COLORS[0],
        markeredgewidth=1.2,
        zorder=6,
    )
    (second_line,) = line_axis.plot(
        positions[1],
        group_data[1]["line_value"].to_numpy(dtype=float),
        color=LINE_COLORS[1],
        linestyle="--",
        linewidth=1.2,
        marker="D",
        markersize=4.8,
        markerfacecolor="#F3E5F5",
        markeredgecolor="#4A148C",
        markeredgewidth=1.2,
        zorder=6,
    )

    category_labels = [
        literal_text(category, text_engine=text_engine) for category in categories
    ]
    bar_axis.set_xticks(x)
    bar_axis.set_xticklabels(category_labels, fontweight="normal", fontsize=7.5)
    if x_label:
        bar_axis.set_xlabel(x_label, fontweight="normal", fontsize=8.0)
    bar_axis.set_ylabel(y_label, fontweight="normal", fontsize=8.0)
    line_axis.set_ylabel(secondary_label, fontweight="normal", fontsize=8.0)
    if title:
        bar_axis.set_title(title, fontweight="normal", fontsize=8.5)

    max_bar = float(data["bar_value"].max())
    max_line = float(data["line_value"].max())
    bar_axis.set_ylim(0.0, max(max_bar * 1.25, 1.0))
    line_axis.set_ylim(0.0, max(max_line * 2.05, 1.0))
    bar_axis.grid(False)
    line_axis.grid(False)
    for axis in (bar_axis, line_axis):
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.8)
            spine.set_color(FRAME_COLOR)

    group_labels = [literal_text(group, text_engine=text_engine) for group in groups]
    first_bar_label = f"{group_labels[0]} {bar_legend_suffix}"
    second_bar_label = f"{group_labels[1]} {bar_legend_suffix}"
    first_line_label = f"{group_labels[0]} {line_legend_suffix}"
    second_line_label = f"{group_labels[1]} {line_legend_suffix}"
    first_patch = mpatches.Patch(
        facecolor=BAR_COLORS[0],
        alpha=BAR_ALPHAS[0],
        hatch="///",
        edgecolor=FRAME_COLOR,
        linewidth=0.3,
        label=first_bar_label,
    )
    second_patch = mpatches.Patch(
        facecolor=BAR_COLORS[1],
        alpha=BAR_ALPHAS[1],
        edgecolor=FRAME_COLOR,
        linewidth=0.3,
        label=second_bar_label,
    )
    first_line.set_label(first_line_label)
    second_line.set_label(second_line_label)
    handles = [first_patch, second_patch, first_line, second_line]
    legend = bar_axis.legend(
        handles,
        [handle.get_label() for handle in handles],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        frameon=True,
        fancybox=False,
        framealpha=0.95,
        edgecolor=FRAME_COLOR,
        fontsize=6.0,
        ncol=2,
        handletextpad=0.4,
        columnspacing=0.8,
    )
    legend.get_frame().set_linewidth(0.4)
    for label in legend.get_texts():
        label.set_fontweight("normal")

    figure.tight_layout()
    return figure
