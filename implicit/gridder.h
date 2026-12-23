// Gridder kernels that use unified shared memory, so the runtime moves the data implicitly.
#pragma once

#include <CL/sycl.hpp>

#include "../common/init.h"


// Run the gridder without any work in the kernel, to measure the overhead of launching it.
void kernel_gridder_empty(
    sycl::queue          q,
    const int            nr_subgrids,
    const int            grid_size,
    const int            subgrid_size,
    const float          image_size,
    const float          w_step_in_lambda,
    const int            nr_channels,
    const int            nr_stations,
    float               *u,
    float               *v,
    float               *w,
    float               *wavenumbers,
    Polarizations       *visibilities,
    float               *spheroidal,
    Polarizations       *aterms,
    Metadata            *metadata,
    std::complex<float> *subgrid);

// Grid the visibilities of every subgrid onto its pixels.
void kernel_gridder(
    sycl::queue          q,
    const int            nr_subgrids,
    const int            grid_size,
    const int            subgrid_size,
    const float          image_size,
    const float          w_step_in_lambda,
    const int            nr_channels,
    const int            nr_stations,
    float               *u,
    float               *v,
    float               *w,
    float               *wavenumbers,
    Polarizations       *visibilities,
    float               *spheroidal,
    Polarizations       *aterms,
    Metadata            *metadata,
    std::complex<float> *subgrid);
