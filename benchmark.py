"""
Run every gridder implementation repeatedly and store the timings for plot.py.

Each run writes the output of one executable to <implementation>/output/<params>/<machine>/<run>. The executables must
be built with the same parameter set as --params (see common/parameters.h and the Makefile).

Machine notes:
- The machines are: i5, gold, platinum (ram384gb), gen9, gen9cpu, iris and iriscpu.
- For GPU runs, select the GPU in the SYCL drivers (gpu_selector) and pass --device gpu for the reference.
- On the Iris Xe MAX, first run: export OverrideDefaultFP64Settings=1 IGC_EnableDPEmulation=1

Usage (from any directory):
    python benchmark.py --machine i5 [--params small|big] [--device cpu|gpu] [--repeat 20]
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_REPEAT = 20


def executables(device: str) -> dict[str, Path]:
    """Return the executable of every implementation.

    Args:
        device: "cpu" or "gpu"; selects the build of the reference implementation.

    Returns:
        A mapping from implementation name to its executable.
    """
    return {
        "reference": ROOT_DIR / "reference" / f"run-gridder-{device}",
        "buffer": ROOT_DIR / "buffer" / "run-gridder",
        "implicit": ROOT_DIR / "implicit" / "run-gridder",
    }


def benchmark(params: str, machine: str, device: str, repeat: int) -> None:
    """Run all implementations repeat times, interleaved, and store their output.

    Args:
        params: The parameter set the executables were built with, "small_param" or "big_param".
        machine: The name of the machine, used as the output directory.
        device: "cpu" or "gpu"; selects the build of the reference implementation.
        repeat: The number of runs per implementation.
    """
    programs = executables(device)
    output_dirs = {name: ROOT_DIR / name / "output" / params / machine for name in programs}
    for directory in output_dirs.values():
        directory.mkdir(parents=True, exist_ok=True)

    for run in range(1, repeat + 1):
        for name, program in programs.items():
            with open(output_dirs[name] / str(run), "w", encoding="utf-8") as output:
                subprocess.run([str(program)], stdout=output, cwd=ROOT_DIR, check=True, text=True)


def main() -> None:
    """Parse the command line and run the benchmark."""
    parser = argparse.ArgumentParser(description="Benchmark the gridder implementations.")
    parser.add_argument("--machine", required=True, help="name of this machine, e.g. i5, gold, platinum, gen9 or iris")
    parser.add_argument("--params", choices=["small", "big"], default="small", help="parameter set the executables were built with")
    parser.add_argument("--device", choices=["cpu", "gpu"], default="cpu", help="device of the reference implementation")
    parser.add_argument("--repeat", type=int, default=DEFAULT_REPEAT, help="number of runs per implementation")
    args = parser.parse_args()

    benchmark(f"{args.params}_param", args.machine, args.device, args.repeat)


if __name__ == "__main__":
    main()
