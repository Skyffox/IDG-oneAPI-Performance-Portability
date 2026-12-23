// Reference gridder kernels, parallelised with OpenMP (and offloaded to a GPU with OpenMP target).
#pragma once

#include <complex>

#include "types.h"


// Run the gridder without any work in the kernel, to measure the overhead of launching it and moving the data.
void kernel_gridder_empty(
    const int   nr_subgrids,
    const int   grid_size,
    const int   subgrid_size,
    const float image_size,
    const float w_step_in_lambda,
    const int   nr_channels,
    const int   nr_stations,
    const idg::UVWCoordinate<float> *uvw,
    const float                     *wavenumbers,
    const std::complex<float>       *visibilities,
    const float                     *spheroidal,
    const std::complex<float>       *aterms,
    const idg::Metadata             *metadata,
          std::complex<float>       *subgrid);

// Grid the visibilities of every subgrid onto its pixels.
void kernel_gridder(
    const int   nr_subgrids,
    const int   grid_size,
    const int   subgrid_size,
    const float image_size,
    const float w_step_in_lambda,
    const int   nr_channels,
    const int   nr_stations,
    const idg::UVWCoordinate<float> *uvw,
    const float                     *wavenumbers,
    const std::complex<float>       *visibilities,
    const float                     *spheroidal,
    const std::complex<float>       *aterms,
    const idg::Metadata             *metadata,
          std::complex<float>       *subgrid);
