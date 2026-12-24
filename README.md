# Introduction
This repository contains IDG (image-domain gridding) implementations for CPUs and GPUs. The reference implementation uses OpenMP pragmas for parallelism; the versions in `buffer` and `implicit` use the oneAPI (SYCL) programming model. The `compare` directory contains sample output from all implemented versions and tests the outputs for correctness against the reference CPU implementation.

IDG is an algorithm from radio astronomy: it places the measurements of a radio telescope (visibilities) on a regular grid, so that an image of the sky can be made with a Fourier transform. It is computationally heavy, because every visibility contributes to many grid pixels and every contribution needs a sine and a cosine. That makes it a realistic test case for running a complex algorithm on different kinds of hardware.

## What is oneAPI?
oneAPI is an open, standards-based programming model, led by Intel, for writing one program that runs on different kinds of processors: CPUs, GPUs and FPGAs. Its core is DPC++ (Data Parallel C++), Intel's compiler for SYCL, a royalty-free standard of the Khronos Group for writing heterogeneous programs in plain C++. Host code and device code (the kernels) live in the same source file, and the device that runs a kernel is chosen at run time. The oneAPI toolkits also contain analysis tools such as Intel Advisor, which produced the roofline reports in `plots/rooflines/`.

## Why oneAPI, and the goal of this thesis
Heterogeneous computing means using the processor that suits a task best, for example a GPU for highly parallel kernels, instead of only the CPU. Traditionally, that requires a separate code base per device type, often in a vendor-specific language such as CUDA. oneAPI aims to remove that barrier:

- **One code base for all devices**: the same SYCL kernel runs on a CPU or a GPU; switching only means selecting another device (`cpu_selector` / `gpu_selector`).
- **Open standards instead of vendor lock-in**: SYCL is an open standard written in standard C++, and implementations exist for hardware of several vendors.
- **Less code to maintain**: there is no second implementation per architecture to keep in sync, which lowers the cost of trying out new hardware.
- **A choice of memory models**: data can be managed explicitly with buffers and accessors (`buffer/`) or implicitly with unified shared memory (`implicit/`), trading control for simplicity.

Portable code is only useful if it is also fast enough, which is exactly the goal of this thesis. To find out whether heterogeneous computing with oneAPI is useful for executing a complex algorithm like IDG: whether a single SYCL code base achieves good performance on both CPUs and GPUs (performance portability), compared with the established OpenMP reference implementation. To that end, the same gridder was implemented with both SYCL memory models and benchmarked, together with the reference, on five different CPUs and two GPUs, measuring the cost of every phase (data creation, initialisation, data transfer and the kernel itself) and checking that every implementation produces the same result.

# Project layout
```
├── common/                  # Code shared by buffer, implicit and compare
│   ├── parameters.h         # Problem size: the small or big parameter set
│   ├── init.h, init.dp.cpp  # Generation of the synthetic input data
│   ├── kernel_math.h        # Pixel and 2x2 matrix helpers for the SYCL kernels
│   └── print.h              # Debug output of the input data and the subgrids
├── reference/               # OpenMP implementation, for the CPU and with GPU offloading
├── buffer/                  # SYCL implementation that moves data with buffers and accessors
├── implicit/                # SYCL implementation that uses unified shared memory
├── compare/                 # Accuracy check of every implementation against the reference
├── plots/                   # Figures and measurements used in the thesis
├── benchmark.py             # Runs every implementation repeatedly and stores the timings
├── plot.py                  # Turns the stored timings into the figures in plots/
├── requirements.txt         # Python packages for plot.py
└── Makefile                 # Builds every implementation and the compare tool
```

## The implementations
The three implementations compute exactly the same thing: they generate the same synthetic observation, run the IDG gridder kernel over every subgrid, and time each phase. They differ only in how they are parallelised and how the data reaches the device, which is what the thesis compares.

- **`reference/`** is the baseline, based on the CPU reference kernel of the IDG library. `types.h` (the `idg::Array*`, `Metadata` and related types) comes from that library unchanged. OpenMP parallelises the loop over subgrids, and `#pragma omp target` offloads it to a GPU in the `run-gridder-gpu` build.
- **`buffer/`** wraps the input arrays in `sycl::buffer` objects; the kernel declares through accessors which data it reads and writes, and the SYCL runtime copies it to and from the device.
- **`implicit/`** allocates the arrays with `malloc_shared` (unified shared memory), so the host and the device use the same pointers and the runtime migrates the data implicitly.

Each implementation directory contains:

| File | Contents |
|------|----------|
| `gridder.h`, `gridder.cpp` / `gridder.dp.cpp` | The gridder kernel, plus an empty kernel with the same data movement that measures the launch and transfer overhead |
| `run-gridder.cpp` / `run-gridder.dp.cpp` | The benchmark program: allocates and initialises the data, runs both kernels and prints the time of every phase |
| `Makefile` | Builds the benchmark program |
| `output/<params>/<machine>/<run>` | The stored output of every benchmark run, read by `plot.py` |

`buffer/` and `implicit/` share their data generation, matrix helpers and debug output through `common/`; `reference/` keeps its own versions (`init.*`, `kernel_math.h`), because it works with the `idg::` types instead of flat arrays.

## Measurements and figures
- **`compare/output/<implementation>/<machine>.txt`** holds the subgrids that every implementation produced on every machine (small parameter set). `compare/run-compare` checks them against the subgrids of the reference implementation on the i5.
- **`plots/small_param/` and `plots/big_param/`** contain the figures that `plot.py` makes from the benchmark output: object creation, initialisation, the empty kernel, the kernel, and the kernel throughput in visibilities.
- **`plots/rooflines/`** contains Intel Advisor roofline reports (open them in a browser), one per machine and implementation.
- **`plots/benchmark_results/`** contains the raw output of the peak-performance benchmarks per machine: `benchmark` (clpeak), `intrinsics_*` (floating-point throughput and memory bandwidth for several instruction sets) and `sincos_*` (throughput of mixed sine/cosine and multiply-add work).

The machines are named after their processor: `i5` (Core i5-6200U), `gold` (Xeon Gold 6128), `platinum` (Xeon Platinum 8153), `gen9cpu` and `gen9` (the Xeon E-2176G and its UHD Graphics P630 GPU), and `iriscpu` and `iris` (the Core i9-10920X and the Iris Xe MAX GPU).

# Requirements
| What | Needed for | Notes |
|------|------------|-------|
| 64-bit Linux | everything | The only tested platform. 32-bit systems and macOS are not supported by the Intel DPC++ compiler. |
| [Intel oneAPI Base Toolkit](https://www.intel.com/content/www/us/en/developer/tools/oneapi/base-toolkit.html) 2021.x or 2022.x | building all programs | Provides `icpx` (reference) and `dpcpp` (buffer, implicit, compare). See [Why an older oneAPI toolkit](#why-an-older-oneapi-toolkit). |
| GNU Make | building | `make` from the repository root builds everything. |
| Intel GPU drivers (Level Zero or OpenCL) | GPU runs only | Needed for `run-gridder-gpu` (OpenMP offloading to `spir64`) and for the SYCL versions with `gpu_selector`. |
| Python 3.7 or newer | `benchmark.py`, `plot.py` | `benchmark.py` only uses the standard library. |
| `numpy`, `matplotlib` 3.4 or newer | `plot.py` | Install with `python -m pip install -r requirements.txt`. |

## Why an older oneAPI toolkit
The code was written and measured between July 2021 and August 2022, with the oneAPI 2021.x and 2022.x releases of that time (the benchmark logs show OpenCL runtime 2021.13). It uses the SYCL interfaces of those releases, several of which newer releases have deprecated or removed:

- **The `dpcpp` compiler command**, used by the Makefiles of `buffer/`, `implicit/` and `compare/`, was deprecated and later removed in favour of `icpx -fsycl`.
- **`#include <CL/sycl.hpp>`** is the pre-SYCL 2020 header; newer releases expect `<sycl/sycl.hpp>`.
- **`cpu_selector{}` / `gpu_selector{}`** are the pre-SYCL 2020 device selector classes; SYCL 2020 replaces them with `sycl::cpu_selector_v` and `sycl::gpu_selector_v`.
- **`buffer.get_access<access::mode::read>(h)`** is the older accessor syntax; SYCL 2020 uses `sycl::accessor(buffer, h, sycl::read_only)`.
- **`Buffer<T>` in `buffer/gridder.h`** names `sycl::detail::aligned_allocator<char>`, an internal type of the DPC++ version of that time that buffers created from a `std::vector` or `std::array` used by default. Newer releases changed that default, so this type, and with it the kernel signatures, would no longer match.

oneAPI 2023.x may still build the code (with deprecation warnings), but this has not been tested. More importantly, the measurements in `plots/` and the outputs in `*/output/` were produced with the 2021/2022 compilers and runtimes; a newer toolchain generates different code, so results built with it are not directly comparable with those in the thesis.

# Environment
Before invoking the compilers, set the environment variables that define the location of the oneAPI components:
```
source /opt/intel/oneapi/setvars.sh
```
Check that `icpx --version` and `dpcpp --version` work afterwards.

On the Iris Xe MAX, double precision is emulated; set these variables before running on that GPU:
```
export OverrideDefaultFP64Settings=1
export IGC_EnableDPEmulation=1
```

# Build
Build everything from the repository root, or run `make` in a single directory:
```
make                # small parameter set (10 stations, 2 timeslots)
make PARAMS=big     # big parameter set (48 stations, 4 timeslots)
make clean
```
Every implementation and the compare tool use the same parameter set, defined in `common/parameters.h`.

The SYCL implementations run on the CPU by default; switch `cpu_selector` to `gpu_selector` in their `run-gridder.dp.cpp` to run on the GPU.

# Run
```
./reference/run-gridder-cpu       # or ./reference/run-gridder-gpu
./buffer/run-gridder
./implicit/run-gridder
```
Every program prints the time of each phase in nanoseconds.

# Benchmark and plot
```
python benchmark.py --machine i5 [--params small|big] [--device cpu|gpu] [--repeat 20]
python plot.py [--params small|big]
```
`benchmark.py` stores the output of every run in `<implementation>/output/<params>/<machine>/<run>`; `plot.py` reads those files and writes the figures to `plots/<params>/`. Build the executables with the same parameter set as `--params`.

# Compare
```
cd compare
./run-compare [output directory]    # default: output/
```
The output directory holds `<implementation>/<machine>.txt` with the subgrids of a run, one complex number per line. Build the compare tool with the parameter set the subgrids were produced with.
