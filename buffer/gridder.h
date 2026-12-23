// Gridder kernels that move their data with SYCL buffers and accessors.
#pragma once

#include <CL/sycl.hpp>

#include "../common/init.h"

// A one-dimensional SYCL buffer, of the type that class template argument deduction gives for a host container.
template <typename T>
using Buffer = sycl::buffer<T, 1, sycl::detail::aligned_allocator<char>, void>;


// Run the gridder without any work in the kernel, to measure the overhead of launching it and moving the data.
void kernel_gridder_empty(
    sycl::queue                q,
    const int                  nr_subgrids,
    const int                  grid_size,
    const int                  subgrid_size,
    const float                image_size,
    const float                w_step_in_lambda,
    const int                  nr_channels,
    const int                  nr_stations,
    Buffer<float>              u,
    Buffer<float>              v,
    Buffer<float>              w,
    Buffer<float>              wavenumbers,
    Buffer<Polarizations>      visibilities,
    Buffer<float>              spheroidal,
    Buffer<Polarizations>      aterms,
    Buffer<Metadata>           metadata,
    Buffer<std::complex<float>> &subgrids);

// Grid the visibilities of every subgrid onto its pixels.
void kernel_gridder(
    sycl::queue                q,
    const int                  nr_subgrids,
    const int                  grid_size,
    const int                  subgrid_size,
    const float                image_size,
    const float                w_step_in_lambda,
    const int                  nr_channels,
    const int                  nr_stations,
    Buffer<float>              u,
    Buffer<float>              v,
    Buffer<float>              w,
    Buffer<float>              wavenumbers,
    Buffer<Polarizations>      visibilities,
    Buffer<float>              spheroidal,
    Buffer<Polarizations>      aterms,
    Buffer<Metadata>           metadata,
    Buffer<std::complex<float>> &subgrids);
