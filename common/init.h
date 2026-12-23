// Generation of the synthetic input data for the SYCL gridders.
//
// Every array is a flat, row-major array whose size follows from parameters.h. The random values come from rand(),
// so call srand() first to get reproducible data.
#pragma once

#include <array>
#include <complex>

#include "parameters.h"

// The baseline, the timestep range, the a-term and the grid position of one subgrid. See initialize_metadata().
using Metadata = std::array<int, 9>;
// The two stations of a baseline.
using StationPair = std::array<int, 2>;
// The four polarizations of a visibility or a-term (xx, xy, yx, yy).
using Polarizations = std::array<std::complex<float>, 4>;


// Fill the u, v and w coordinates [NR_BASELINES * NR_TIMESTEPS] with an ellipse per baseline.
void initialize_uvw(float *u, float *v, float *w);

// Fill the channel frequencies [NR_CHANNELS].
void initialize_frequencies(double *frequencies);

// Compute the wavenumber of every channel frequency [NR_CHANNELS].
void initialize_wavenumbers(const double *frequencies, float *wavenumbers);

// Fill the visibilities [NR_BASELINES * NR_TIMESTEPS * NR_CHANNELS] of a single point source.
void initialize_visibilities(const double *frequencies, const float *u, const float *v, Polarizations *visibilities);

// Fill the station pair of every baseline [NR_BASELINES].
void initialize_baselines(StationPair *stations);

// Fill the spheroidal taper [SUBGRID_SIZE * SUBGRID_SIZE].
void initialize_spheroidal(float *spheroidal);

// Fill the a-terms [NR_TIMESLOTS * NR_STATIONS * SUBGRID_SIZE * SUBGRID_SIZE] from the spheroidal.
void initialize_aterms(const float *spheroidal, Polarizations *aterms);

// Fill the metadata of every subgrid [NR_BASELINES * NR_TIMESLOTS].
void initialize_metadata(const StationPair *stations, Metadata *metadata);

// Fill the subgrids [NR_SUBGRIDS * NR_CORRELATIONS * SUBGRID_SIZE * SUBGRID_SIZE] with a recognisable pattern.
void initialize_subgrids(std::complex<float> *subgrid);
