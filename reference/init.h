// Generation of the synthetic input data for the reference gridder.
//
// The random values come from rand(), so call srand() first to get reproducible data.
#pragma once

#include <complex>

#include "../common/parameters.h"
#include "kernel_math.h"
#include "types.h"


// Fill the uvw coordinates [baselines][timesteps] with an ellipse per baseline.
void initialize_uvw(unsigned int grid_size, idg::Array2D<idg::UVWCoordinate<float>> &uvw);

// Fill the channel frequencies.
void initialize_frequencies(idg::Array1D<float> &frequencies);

// Compute the wavenumber of every channel frequency.
void initialize_wavenumbers(const idg::Array1D<float> &frequencies, idg::Array1D<float> &wavenumbers);

// Fill the visibilities [baselines][timesteps][channels] of a single point source.
void initialize_visibilities(
    unsigned int grid_size,
    float image_size,
    const idg::Array1D<float> &frequencies,
    const idg::Array2D<idg::UVWCoordinate<float>> &uvw,
    idg::Array3D<idg::Visibility<std::complex<float>>> &visibilities);

// Fill the station pair of every baseline.
void initialize_baselines(unsigned int nr_stations, idg::Array1D<idg::Baseline> &baselines);

// Fill the spheroidal taper [subgrid size][subgrid size].
void initialize_spheroidal(idg::Array2D<float> &spheroidal);

// Fill the a-terms [timeslots][stations][subgrid size][subgrid size] from the spheroidal.
void initialize_aterms(const idg::Array2D<float> &spheroidal, idg::Array4D<idg::Matrix2x2<std::complex<float>>> &aterms);

// Fill the metadata of every subgrid.
void initialize_metadata(
    unsigned int grid_size,
    unsigned int nr_timeslots,
    unsigned int nr_timesteps_subgrid,
    const idg::Array1D<idg::Baseline> &baselines,
    idg::Array1D<idg::Metadata> &metadata);

// Fill the subgrids [subgrids][correlations][subgrid size][subgrid size] with a recognisable pattern.
void initialize_subgrids(idg::Array4D<std::complex<float>> &subgrids);
