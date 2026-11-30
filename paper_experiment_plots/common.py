"""Shared validation, rendering, and provenance helpers."""

from __future__ import annotations

import json
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd

from . import __version__


STYLE_PROFILE = "seven-figure-ieee-latex/1.0"
FIGURE_SIZE = (3.6, 2.45)
PALETTE = ("#1F77B4", "#FF7F0E", "#2CA02C", "#D62728")
# The isolated figures resolve both middle display names through the template's
# solid-line fallback; only the fourth trace is dotted.  Preserve rendered state,
# including that name-to-style resolution, rather than the template's unused keys.
LINE_STYLES = ("-", "-", "-", ":")
MARKERS = ("o", "s", "^", "D", "v", "P", "X")
HATCHES = ("///", "", "\\\\", "xx", "..", "++")
SUPPORTED_FORMATS = ("pdf", "svg", "png")
TEXT_ENGINES = ("latex", "native")
LATEX_PREAMBLE = "\n".join(
    (
        r"\usepackage{times}",
        r"\usepackage{amsmath}",
        r"\usepackage{amsfonts}",
        r"\usepackage{amssymb}",
    )
)
LATEX_REQUIRED_PROGRAMS = ("latex", "kpsewhich", "dvipng")
LATEX_REQUIRED_PACKAGES = ("times.sty", "amsmath.sty", "amsfonts.sty", "amssymb.sty")
_SAFE_STEM = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_LATEX_SPECIALS = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "#": r"\#",
    "$": r"\$",
    "%": r"\%",
    "&": r"\&",
    "_": r"\_",
    "^": r"\textasciicircum{}",
    "~": r"\textasciitilde{}",
}


class PlotDataError(ValueError):
    """Raised when an input table violates a template data contract."""


class PlotDependencyError(PlotDataError):
    """Raised when the selected typography engine is unavailable."""


def normalize_text_engine(text_engine: str) -> str:
    normalized = text_engine.strip().lower()
    if normalized not in TEXT_ENGINES:
        raise PlotDataError(
            f"unknown text engine {text_engine!r}; choose one of {', '.join(TEXT_ENGINES)}"
        )
    return normalized


@lru_cache(maxsize=1)
def latex_environment_report() -> dict[str, Any]:
    programs = {name: shutil.which(name) for name in LATEX_REQUIRED_PROGRAMS}
    missing = [f"program:{name}" for name, path in programs.items() if path is None]
    package_paths: dict[str, str | None] = {
        package: None for package in LATEX_REQUIRED_PACKAGES
    }
    kpsewhich = programs.get("kpsewhich")
    if kpsewhich is not None:
        for package in LATEX_REQUIRED_PACKAGES:
            completed = subprocess.run(
                [kpsewhich, package],
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            resolved = completed.stdout.strip()
            if completed.returncode == 0 and resolved:
                package_paths[package] = resolved
            else:
                missing.append(f"package:{package}")
    else:
        missing.extend(f"package:{package}" for package in LATEX_REQUIRED_PACKAGES)

    latex_version = None
    latex = programs.get("latex")
    if latex is not None:
        completed = subprocess.run(
            [latex, "--version"],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if completed.stdout:
            latex_version = completed.stdout.splitlines()[0].strip()
    return {
        "ready": not missing,
        "programs": programs,
        "packages": package_paths,
        "latex_version": latex_version,
        "preamble": LATEX_PREAMBLE,
        "missing": missing,
    }


def ensure_latex_environment() -> dict[str, Any]:
    report = latex_environment_report()
    if not report["ready"]:
        raise PlotDependencyError(
            "LaTeX text engine is unavailable; missing "
            + ", ".join(report["missing"])
            + ". Install TeX Live or MiKTeX with the Times and AMS packages. "
            "Formal paper plots must not silently fall back to native text."
        )
    return report


def literal_text(value: object, *, text_engine: str = "latex") -> str:
    """Render data-derived labels literally while allowing explicit labels to use TeX."""

    text = str(value)
    if normalize_text_engine(text_engine) == "native":
        return text
    return "".join(_LATEX_SPECIALS.get(character, character) for character in text)


def configure_style(*, text_engine: str = "latex") -> None:
    """Apply the fully explicit seven-figure reference style.

    No external ``mplstyle`` file participates in this configuration.  Formal
    rendering changes only the glyph engine: all geometry and artist styling
    remain identical between the ``latex`` and explicit-preview ``native`` modes.
    """

    engine = normalize_text_engine(text_engine)
    if engine == "latex":
        ensure_latex_environment()

    plt.style.use("default")
    plt.rcParams.update(
        {
            "figure.figsize": FIGURE_SIZE,
            "figure.dpi": 150,
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
            "font.family": "serif",
            # Avoid Matplotlib loading mathptmx for the Times font alias.
            # The preamble selects Times text while retaining Computer Modern math,
            # matching the manuscript's IEEEtaes class.
            "font.serif": (["Computer Modern Roman"] if engine == "latex"
                           else ["Times New Roman", "Times", "DejaVu Serif"]),
            "font.size": 8.0,
            "font.weight": "normal",
            "axes.labelsize": 8.0,
            "axes.labelweight": "normal",
            "axes.titlesize": 8.5,
            "axes.titleweight": "normal",
            "axes.linewidth": 0.8,
            "axes.grid": False,
            "axes.axisbelow": True,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.minor.width": 0.6,
            "ytick.minor.width": 0.6,
            "legend.fontsize": 7.0,
            "legend.frameon": True,
            "legend.fancybox": False,
            "legend.framealpha": 0.95,
            "legend.edgecolor": "#1A1A1A",
            "legend.handlelength": 2.0,
            "legend.handletextpad": 0.8,
            "legend.columnspacing": 2.0,
            "lines.linewidth": 1.5,
            "lines.markersize": 6.0,
            "patch.linewidth": 1.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "mathtext.fontset": "stix",
            "text.usetex": engine == "latex",
            "text.latex.preamble": LATEX_PREAMBLE if engine == "latex" else "",
        }
    )


def require_columns(frame: pd.DataFrame, columns: Iterable[str]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise PlotDataError("missing required column(s): " + ", ".join(missing))
    if frame.empty:
        raise PlotDataError("input table contains no rows")


def numeric_frame(frame: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    converted = frame.copy()
    for column in columns:
        try:
            converted[column] = pd.to_numeric(converted[column], errors="raise")
        except (TypeError, ValueError) as exc:
            raise PlotDataError(f"column {column!r} must be numeric") from exc
        values = converted[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise PlotDataError(f"column {column!r} contains a missing or non-finite value")
    return converted


def ordered_values(series: pd.Series) -> list[str]:
    values = series.astype(str).tolist()
    return list(dict.fromkeys(values))


def validate_rectangular_series(
    frame: pd.DataFrame,
    *,
    time_column: str = "time",
    series_column: str = "method",
) -> tuple[list[float], list[str]]:
    if frame.duplicated([time_column, series_column]).any():
        raise PlotDataError(
            f"each ({time_column}, {series_column}) pair must occur exactly once"
        )
    times = sorted(frame[time_column].astype(float).unique().tolist())
    series = ordered_values(frame[series_column])
    expected = {(time, name) for time in times for name in series}
    actual = {
        (float(time), str(name))
        for time, name in frame[[time_column, series_column]].itertuples(index=False)
    }
    if actual != expected:
        raise PlotDataError("every method must contain the same complete time grid")
    return times, series


def shared_by_time(
    frame: pd.DataFrame,
    value_column: str,
    *,
    time_column: str = "time",
) -> np.ndarray:
    grouped = frame.groupby(time_column, sort=True)[value_column]
    spread = grouped.max() - grouped.min()
    scale = grouped.apply(lambda values: max(1.0, float(np.abs(values).max())))
    if bool((spread > 1e-10 * scale).any()):
        raise PlotDataError(
            f"column {value_column!r} must have one shared value at each time"
        )
    return grouped.first().sort_index().to_numpy(dtype=float)


def padded_limits(values: Sequence[float], *, include_zero: bool = False) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    low = float(np.min(array))
    high = float(np.max(array))
    if include_zero:
        low = min(low, 0.0)
        high = max(high, 0.0)
    if np.isclose(low, high):
        padding = max(abs(low) * 0.08, 1.0)
    else:
        padding = 0.08 * (high - low)
    return low - padding, high + padding


def style_for(index: int) -> dict[str, str]:
    return {
        "color": PALETTE[index % len(PALETTE)],
        "linestyle": LINE_STYLES[index % len(LINE_STYLES)],
        "marker": MARKERS[index % len(MARKERS)],
    }


def sampled_horizon(values: Sequence[float]) -> tuple[float, float, float, float]:
    """Return the left-edge sample horizon and locked major/minor tick spacing.

    The reference trajectories store samples at interval starts.  Consequently
    the displayed horizon ends one median sample after the final timestamp and
    is divided into eight major and sixteen minor intervals.
    """

    array = np.asarray(values, dtype=float)
    if array.size < 2:
        raise PlotDataError("time series requires at least two timestamps")
    if not np.all(np.diff(array) > 0.0):
        raise PlotDataError("time values must be strictly increasing")
    step = float(np.median(np.diff(array)))
    start = float(array[0])
    end = float(array[-1] + step)
    span = end - start
    if span <= 0.0:
        raise PlotDataError("time horizon must be positive")
    return start, end, span / 8.0, span / 16.0


def load_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise PlotDataError(f"input CSV does not exist: {path}")
    try:
        return pd.read_csv(path)
    except Exception as exc:  # pandas exposes several parser/encoding exception types
        raise PlotDataError(f"cannot read CSV {path}: {exc}") from exc


def validate_stem(stem: str) -> str:
    if not _SAFE_STEM.fullmatch(stem):
        raise PlotDataError(
            "output stem must begin with an alphanumeric character and contain only "
            "letters, digits, dot, underscore, or hyphen"
        )
    return stem


def normalize_formats(formats: Iterable[str]) -> tuple[str, ...]:
    normalized = tuple(dict.fromkeys(item.lower().lstrip(".") for item in formats))
    if not normalized:
        raise PlotDataError("at least one output format is required")
    unsupported = sorted(set(normalized) - set(SUPPORTED_FORMATS))
    if unsupported:
        raise PlotDataError("unsupported output format(s): " + ", ".join(unsupported))
    return normalized


def save_figure(
    figure: plt.Figure,
    output_dir: Path,
    stem: str,
    *,
    formats: Iterable[str] = SUPPORTED_FORMATS,
    dpi: int = 600,
    overwrite: bool = False,
    crop: bool = True,
    bbox_inches: Bbox | None = None,
) -> list[Path]:
    stem = validate_stem(stem)
    selected_formats = normalize_formats(formats)
    output_dir.mkdir(parents=True, exist_ok=True)
    requested_paths = [output_dir / f"{stem}.{suffix}" for suffix in selected_formats]
    existing = [path for path in requested_paths if path.exists()]
    if existing and not overwrite:
        raise PlotDataError(
            "refusing to overwrite existing output(s): "
            + ", ".join(path.name for path in existing)
            + "; pass --force to replace them"
        )
    outputs: list[Path] = []
    for suffix, path in zip(selected_formats, requested_paths, strict=True):
        save_options: dict[str, Any] = {
            "format": suffix,
            "bbox_inches": bbox_inches if bbox_inches is not None else ("tight" if crop else figure.bbox_inches),
            "pad_inches": 0.03 if crop else 0.0,
        }
        if suffix == "png":
            save_options["dpi"] = dpi
        if suffix == "pdf":
            save_options["metadata"] = {
                "Title": stem,
                "Creator": f"paper-experiment-plots {__version__}",
            }
        figure.savefig(path, **save_options)
        outputs.append(path)
    return outputs


def package_version(distribution: str) -> str | None:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def append_manifest(
    output_dir: Path,
    *,
    template: str,
    stem: str,
    source_kind: str,
    source_path: Path | None,
    outputs: Sequence[Path],
    options: Mapping[str, Any],
    manifest_name: str = "plot-manifest.jsonl",
) -> Path:
    manifest_path = output_dir / manifest_name
    source_record: dict[str, Any] = {"kind": source_kind}
    if source_path is not None:
        resolved = source_path.resolve()
        source_record.update(
            {
                "path": str(resolved),
                "size_bytes": resolved.stat().st_size,
            }
        )
    environment: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "matplotlib": matplotlib.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scienceplots": package_version("SciencePlots"),
        "text_engine": options.get("text_engine"),
        "style_profile": STYLE_PROFILE,
    }
    if options.get("text_engine") == "latex":
        environment["latex"] = ensure_latex_environment()
    record = {
        "schema_version": "experiment-plot-record/1.1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "module": "experiment-plotting",
        "module_version": __version__,
        "template": template,
        "stem": stem,
        "source": source_record,
        "options": dict(options),
        "environment": environment,
        "outputs": [
            {
                "path": str(path.resolve()),
                "format": path.suffix.lstrip("."),
                "size_bytes": path.stat().st_size,
            }
            for path in outputs
        ],
        "command": " ".join(sys.argv),
    }
    with manifest_path.open("a", encoding="utf-8", newline="\n") as handle:
        json.dump(record, handle, ensure_ascii=False, sort_keys=True)
        handle.write("\n")
    return manifest_path
