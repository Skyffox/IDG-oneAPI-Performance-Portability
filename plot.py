"""
Plot the benchmark results stored by benchmark.py.

Every figure has a cluster of bars per implementation and a bar per machine, showing the mean over all runs with the
standard deviation as error bar. The figures are written to plots/<params>/.

Usage (from any directory):
    python plot.py [--params small|big]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams.update({"font.size": 22})

import matplotlib.pyplot as plt  # noqa: E402  (the backend must be selected first)
import numpy as np  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parent
IMPLEMENTATIONS = ["reference", "implicit", "buffer"]
IMPLEMENTATION_LABELS = ["Reference", "Implicit", "Buffer"]

# The machines in the order of their bars, with the name of their output directory and their legend label.
MACHINES = [
    ("i5", "Core i5-6200U CPU @ 2.30GHz"),
    ("gold", "Xeon Gold 6128 CPU @ 3.40GHz"),
    ("platinum", "Xeon Platinum 8153 CPU @ 2.00GHz"),
    ("gen9cpu", "Xeon E-2176G CPU @ 3.70GHz"),
    ("iriscpu", "Core i9-10920X CPU @ 3.50GHz"),
    ("gen9", "UHD Graphics P630"),
    ("iris", "Iris Xe MAX Graphics"),
]

# (stations, timeslots) per parameter set; must match common/parameters.h.
PARAMETER_SETS = {"small_param": (10, 2), "big_param": (48, 4)}
NR_TIMESTEPS_SUBGRID = 128
NR_CHANNELS = 16

# The width of a single bar.
BAR_WIDTH = 0.12

# Every executable prints one value in nanoseconds per line; the SYCL implementations first print the device name.
# The statistics computed from them, in order, are:
#   reference/implicit: creation | initialisation | empty kernel | kernel | kernel + empty kernel
#   buffer:             creation | initialisation | buffer creation | empty kernel | kernel |
#                       initialisation + buffer creation | kernel + empty kernel
# The measured kernel time is shown as "kernel minus empty"; the kernel plus the empty kernel as "kernel duration".


@dataclass(frozen=True)
class Figure:
    """One figure: which statistic it shows per implementation, and how."""

    name: str
    statistic: dict[str, int]
    per_visibility: bool = False


def statistics(reference: int, buffer: int) -> dict[str, int]:
    """Return the index of a statistic per implementation; implicit has the same layout as reference."""
    return {"reference": reference, "implicit": reference, "buffer": buffer}


FIGURES = [
    Figure("create", statistics(0, 0)),
    Figure("init", statistics(1, 5)),
    Figure("empty_kernel", statistics(2, 3)),
    Figure("kernel_duration", statistics(4, 6)),
    Figure("kernel_minus_empty", statistics(3, 4)),
    Figure("kernel_duration_visibilities", statistics(4, 6), per_visibility=True),
    Figure("kernel_minus_empty_visibilities", statistics(3, 4), per_visibility=True),
]


def read_timings(directory: Path, has_device_line: bool) -> list[list[float]]:
    """Read the timings of every run in a directory, in milliseconds.

    Args:
        directory: The directory with one output file per run.
        has_device_line: Whether the first non-empty line is the device name instead of a timing.

    Returns:
        A list per run with the value of every timing line.
    """
    runs = []
    for path in sorted(file for file in directory.iterdir() if file.is_file()):
        lines = [line.split() for line in path.read_text(encoding="utf-8").splitlines() if line.split()]
        if has_device_line:
            lines = lines[1:]
        runs.append([float(words[-1]) / 1_000_000 for words in lines])
    return runs


def summarise(directory: Path, implementation: str) -> list[tuple[float, float]]:
    """Compute the mean and standard deviation of every statistic of one implementation on one machine.

    Args:
        directory: The directory with one output file per run.
        implementation: "reference", "implicit" or "buffer".

    Returns:
        The (mean, standard deviation) of every statistic, in the order described at the top of this file.
    """
    runs = read_timings(directory, has_device_line=implementation != "reference")
    columns = [list(column) for column in zip(*runs)]

    if implementation == "buffer":
        columns.append([run[1] + run[2] for run in runs])  # Initialisation + buffer creation.
        columns.append([run[4] + run[3] for run in runs])  # Kernel + empty kernel.
    else:
        columns.append([run[3] + run[2] for run in runs])  # Kernel + empty kernel.

    return [(float(np.mean(column)), float(np.std(column))) for column in columns]


def plot(figure: Figure, results: dict[str, dict[str, list[tuple[float, float]]]], params: str) -> None:
    """Draw and save one figure.

    Args:
        figure: The figure to draw.
        results: The statistics per machine and implementation; machines without data are left out.
        params: The parameter set, "small_param" or "big_param".
    """
    stations, timeslots = PARAMETER_SETS[params]
    visibilities = (stations * (stations - 1)) // 2 * NR_TIMESTEPS_SUBGRID * timeslots * NR_CHANNELS

    x = np.arange(len(IMPLEMENTATIONS))
    fig, ax = plt.subplots()
    fig.set_figwidth(15)
    fig.set_figheight(10)

    for position, (machine, label) in enumerate(MACHINES):
        if machine not in results:
            continue
        stats = [results[machine][implementation][figure.statistic[implementation]] for implementation in IMPLEMENTATIONS]
        means = [mean for mean, _ in stats]
        offset = BAR_WIDTH * (position - 3)

        if figure.per_visibility:
            bars = ax.bar(x + offset, np.around(np.divide(visibilities, means)), BAR_WIDTH, label=label, edgecolor="k")
        else:
            heights = np.around(means)
            # Bars that round to zero get no error bar.
            errors = [0 if height == 0 else deviation for height, (_, deviation) in zip(heights, stats)]
            bars = ax.bar(x + offset, heights, BAR_WIDTH, yerr=errors, label=label, edgecolor="k")
        ax.bar_label(bars, fontsize=12)

    ax.set_ylabel("Visibilities per second" if figure.per_visibility else "Execution time (in milliseconds)")
    ax.set_xlabel("Different implementations and hardware")
    ax.set_xticks(x)
    ax.set_xticklabels(IMPLEMENTATION_LABELS)
    ax.legend(fontsize=14, bbox_to_anchor=(0.0, 1.02, 1.0, 0.102), loc=3, ncol=3, mode="expand", borderaxespad=0.0)

    plt.grid(True)
    fig.tight_layout()

    output_dir = ROOT_DIR / "plots" / params
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / f"{params}_{figure.name}.png")
    plt.close(fig)


def main() -> None:
    """Read all benchmark results of a parameter set and draw every figure."""
    parser = argparse.ArgumentParser(description="Plot the benchmark results.")
    parser.add_argument("--params", choices=["small", "big"], default="small", help="parameter set to plot")
    params = f"{parser.parse_args().params}_param"

    results = {}
    for machine, _ in MACHINES:
        directories = {implementation: ROOT_DIR / implementation / "output" / params / machine for implementation in IMPLEMENTATIONS}
        if all(directory.is_dir() for directory in directories.values()):
            results[machine] = {implementation: summarise(directory, implementation) for implementation, directory in directories.items()}

    for figure in FIGURES:
        plot(figure, results, params)


if __name__ == "__main__":
    main()
