// Benchmark of the gridder that uses unified shared memory.
#include <CL/sycl.hpp>

#include <chrono>
#include <cstdlib>
#include <iostream>

#include "../common/init.h"
#include "../common/print.h"
#include "gridder.h"

// Use the std::chrono names explicitly through this namespace: some of them also exist in sycl.
using namespace sycl;
using namespace std::chrono;


int main(int argc, char **argv)
{
    // NOTE: switch between cpu_selector and gpu_selector to choose the device.
    queue q(cpu_selector{});
    std::cout << ">> Selected device: " << device{cpu_selector{}}.get_info<info::device::name>() << "\n";

    // Shared allocations are accessible from both the host and the device.
    auto begin_create = steady_clock::now();
    float *u                     = malloc_shared<float>(NR_BASELINES * NR_TIMESTEPS, q);
    float *v                     = malloc_shared<float>(NR_BASELINES * NR_TIMESTEPS, q);
    float *w                     = malloc_shared<float>(NR_BASELINES * NR_TIMESTEPS, q);
    double *frequencies          = malloc_shared<double>(NR_CHANNELS, q);
    float *wavenumbers           = malloc_shared<float>(NR_CHANNELS, q);
    Polarizations *visibilities  = malloc_shared<Polarizations>(NR_BASELINES * NR_TIMESTEPS * NR_CHANNELS, q);
    StationPair *stations        = malloc_shared<StationPair>(NR_BASELINES, q);
    float *spheroidal            = malloc_shared<float>(SUBGRID_SIZE * SUBGRID_SIZE, q);
    Polarizations *aterms        = malloc_shared<Polarizations>(NR_TIMESLOTS * NR_STATIONS * SUBGRID_SIZE * SUBGRID_SIZE, q);
    Metadata *metadata           = malloc_shared<Metadata>(NR_SUBGRIDS, q);
    std::complex<float> *subgrid = malloc_shared<std::complex<float>>(NR_SUBGRIDS * NR_CORRELATIONS * SUBGRID_SIZE * SUBGRID_SIZE, q);
    auto end_create = steady_clock::now();

    srand(0);

    auto begin_init = steady_clock::now();
    initialize_uvw(u, v, w);
    initialize_frequencies(frequencies);
    initialize_wavenumbers(frequencies, wavenumbers);
    initialize_visibilities(frequencies, u, v, visibilities);
    initialize_baselines(stations);
    initialize_spheroidal(spheroidal);
    initialize_aterms(spheroidal, aterms);
    initialize_metadata(stations, metadata);
    initialize_subgrids(subgrid);
    auto end_init = steady_clock::now();

    // Debug output; the ones marked "large" print a line per element.
    // print_uvw(u, v, w);                  // large
    // print_frequencies(frequencies);
    // print_wavenumbers(wavenumbers);
    // print_visibilities(visibilities);    // large
    // print_baselines(stations);
    // print_spheroidal(spheroidal);
    // print_aterms(aterms);                // large
    // print_metadata(metadata);
    // print_subgrids(subgrid);             // large

    // The empty kernel measures the overhead of launching a kernel.
    auto begin_kernel_empty = steady_clock::now();
    kernel_gridder_empty(
        q, NR_SUBGRIDS, GRID_SIZE, SUBGRID_SIZE, IMAGE_SIZE, W_STEP, NR_CHANNELS, NR_STATIONS,
        u, v, w, wavenumbers, visibilities, spheroidal, aterms, metadata, subgrid);
    auto end_kernel_empty = steady_clock::now();

    auto begin_kernel = steady_clock::now();
    kernel_gridder(
        q, NR_SUBGRIDS, GRID_SIZE, SUBGRID_SIZE, IMAGE_SIZE, W_STEP, NR_CHANNELS, NR_STATIONS,
        u, v, w, wavenumbers, visibilities, spheroidal, aterms, metadata, subgrid);
    auto end_kernel = steady_clock::now();

    auto create_time       = duration_cast<nanoseconds>(end_create - begin_create).count();
    auto init_time         = duration_cast<nanoseconds>(end_init - begin_init).count();
    auto kernel_time_empty = duration_cast<nanoseconds>(end_kernel_empty - begin_kernel_empty).count();
    auto kernel_time       = duration_cast<nanoseconds>(end_kernel - begin_kernel).count();

    // plot.py parses these lines: the value is the last word of every line.
    std::cout << ">> Object creation:         " << create_time << std::endl;
    std::cout << ">> Object initialisation:   " << init_time << std::endl;
    std::cout << ">> Kernel duration (empty): " << kernel_time_empty << std::endl;
    std::cout << ">> Kernel duration:         " << kernel_time << std::endl;
    std::cout << std::endl;

    free(u, q);
    free(v, q);
    free(w, q);
    free(frequencies, q);
    free(wavenumbers, q);
    free(visibilities, q);
    free(stations, q);
    free(spheroidal, q);
    free(aterms, q);
    free(metadata, q);
    free(subgrid, q);

    return EXIT_SUCCESS;
}
