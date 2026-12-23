// Benchmark of the gridder that moves its data with SYCL buffers.
#include <CL/sycl.hpp>

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <vector>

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

    // The big arrays are std::vectors, because as std::arrays the big parameter set overflows the stack. Unlike
    // std::array, std::vector initialises its elements, so this measurement includes that work.
    auto begin_create = steady_clock::now();
    std::vector<float> u(NR_BASELINES * NR_TIMESTEPS);
    std::vector<float> v(NR_BASELINES * NR_TIMESTEPS);
    std::vector<float> w(NR_BASELINES * NR_TIMESTEPS);
    std::array<double, NR_CHANNELS> frequencies;
    std::array<float, NR_CHANNELS> wavenumbers;
    std::vector<Polarizations> visibilities(NR_BASELINES * NR_TIMESTEPS * NR_CHANNELS);
    std::array<StationPair, NR_BASELINES> stations;
    std::array<float, SUBGRID_SIZE * SUBGRID_SIZE> spheroidal;
    std::vector<Polarizations> aterms(NR_TIMESLOTS * NR_STATIONS * SUBGRID_SIZE * SUBGRID_SIZE);
    std::array<Metadata, NR_SUBGRIDS> metadata;
    std::vector<std::complex<float>> subgrids(NR_SUBGRIDS * NR_CORRELATIONS * SUBGRID_SIZE * SUBGRID_SIZE);
    auto end_create = steady_clock::now();

    srand(0);

    auto begin_init = steady_clock::now();
    initialize_uvw(u.data(), v.data(), w.data());
    initialize_frequencies(frequencies.data());
    initialize_wavenumbers(frequencies.data(), wavenumbers.data());
    initialize_visibilities(frequencies.data(), u.data(), v.data(), visibilities.data());
    initialize_baselines(stations.data());
    initialize_spheroidal(spheroidal.data());
    initialize_aterms(spheroidal.data(), aterms.data());
    initialize_metadata(stations.data(), metadata.data());
    initialize_subgrids(subgrids.data());
    auto end_init = steady_clock::now();

    auto begin_buffer = steady_clock::now();
    buffer u_buf(u);
    buffer v_buf(v);
    buffer w_buf(w);
    buffer wavenumbers_buf(wavenumbers);
    buffer visibilities_buf(visibilities);
    buffer spheroidal_buf(spheroidal);
    buffer aterms_buf(aterms);
    buffer metadata_buf(metadata);
    buffer subgrids_buf(subgrids);
    auto end_buffer = steady_clock::now();

    // Debug output; the ones marked "large" print a line per element.
    // print_uvw(u.data(), v.data(), w.data());   // large
    // print_frequencies(frequencies.data());
    // print_wavenumbers(wavenumbers.data());
    // print_visibilities(visibilities.data());   // large
    // print_baselines(stations.data());
    // print_spheroidal(spheroidal.data());
    // print_aterms(aterms.data());               // large
    // print_metadata(metadata.data());
    // print_subgrids(subgrids.data());           // large

    // The empty kernel measures the overhead of launching a kernel and moving its data.
    auto begin_kernel_empty = steady_clock::now();
    kernel_gridder_empty(
        q, NR_SUBGRIDS, GRID_SIZE, SUBGRID_SIZE, IMAGE_SIZE, W_STEP, NR_CHANNELS, NR_STATIONS,
        u_buf, v_buf, w_buf, wavenumbers_buf, visibilities_buf, spheroidal_buf, aterms_buf, metadata_buf, subgrids_buf);
    auto end_kernel_empty = steady_clock::now();

    auto begin_kernel = steady_clock::now();
    kernel_gridder(
        q, NR_SUBGRIDS, GRID_SIZE, SUBGRID_SIZE, IMAGE_SIZE, W_STEP, NR_CHANNELS, NR_STATIONS,
        u_buf, v_buf, w_buf, wavenumbers_buf, visibilities_buf, spheroidal_buf, aterms_buf, metadata_buf, subgrids_buf);
    // A host accessor waits until the subgrids are back in host memory.
    subgrids_buf.get_access<access::mode::read>();
    auto end_kernel = steady_clock::now();

    auto create_time       = duration_cast<nanoseconds>(end_create - begin_create).count();
    auto init_time         = duration_cast<nanoseconds>(end_init - begin_init).count();
    auto buffer_time       = duration_cast<nanoseconds>(end_buffer - begin_buffer).count();
    auto kernel_time_empty = duration_cast<nanoseconds>(end_kernel_empty - begin_kernel_empty).count();
    auto kernel_time       = duration_cast<nanoseconds>(end_kernel - begin_kernel).count();

    // plot.py parses these lines: the value is the last word of every line.
    std::cout << ">> Object creation:         " << create_time << std::endl;
    std::cout << ">> Object initialisation:   " << init_time << std::endl;
    std::cout << ">> Buffer:                  " << buffer_time << std::endl;
    std::cout << ">> Kernel duration (empty): " << kernel_time_empty << std::endl;
    std::cout << ">> Kernel duration:         " << kernel_time << std::endl;
    std::cout << std::endl;

    return EXIT_SUCCESS;
}
