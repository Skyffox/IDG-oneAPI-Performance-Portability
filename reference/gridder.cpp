#include "gridder.h"

#include <cmath>
#include <cstring>

#include "init.h"

namespace {

// Number of elements of every array that is mapped to the device by the OpenMP target regions.
constexpr int SUBGRIDS_SIZE     = NR_SUBGRIDS * NR_CORRELATIONS * SUBGRID_SIZE * SUBGRID_SIZE;
constexpr int UVW_SIZE          = NR_BASELINES * NR_TIMESTEPS;
constexpr int VISIBILITIES_SIZE = NR_BASELINES * NR_TIMESTEPS * NR_CHANNELS * NR_CORRELATIONS;
constexpr int ATERMS_SIZE       = NR_TIMESLOTS * NR_STATIONS * SUBGRID_SIZE * SUBGRID_SIZE * NR_CORRELATIONS;
constexpr int METADATA_SIZE     = NR_SUBGRIDS;
constexpr int SPHEROIDAL_SIZE   = SUBGRID_SIZE * SUBGRID_SIZE;

}  // namespace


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
          std::complex<float>       *subgrid)
{
    // The time offsets are relative to the first subgrid.
    const int baseline_offset_1 = metadata[0].baseline_offset;

    // Map the same data as the real kernel, but only load the metadata of every subgrid.
    #pragma omp target map(from: subgrid[0:SUBGRIDS_SIZE]), map(to: uvw[0:UVW_SIZE], wavenumbers[0:NR_CHANNELS], visibilities[0:VISIBILITIES_SIZE], spheroidal[0:SPHEROIDAL_SIZE], aterms[0:ATERMS_SIZE], metadata[0:METADATA_SIZE])
    #pragma omp parallel for
    for (int s = 0; s < nr_subgrids; s++) {
        const idg::Metadata m  = metadata[s];
        const int time_offset  = (m.baseline_offset - baseline_offset_1) + m.time_offset;
        const int nr_timesteps = m.nr_timesteps;
        const int aterm_index  = m.aterm_index;
        const int station1     = m.baseline.station1;
        const int station2     = m.baseline.station2;
        const int x_coordinate = m.coordinate.x;
        const int y_coordinate = m.coordinate.y;
        const float w_offset_in_lambda = w_step_in_lambda * (m.coordinate.z + 0.5);
    }
}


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
          std::complex<float>       *subgrid)
{
    // The time offsets are relative to the first subgrid.
    const int baseline_offset_1 = metadata[0].baseline_offset;

    // Iterate all subgrids.
    #pragma omp target map(from: subgrid[0:SUBGRIDS_SIZE]), map(to: uvw[0:UVW_SIZE], wavenumbers[0:NR_CHANNELS], visibilities[0:VISIBILITIES_SIZE], spheroidal[0:SPHEROIDAL_SIZE], aterms[0:ATERMS_SIZE], metadata[0:METADATA_SIZE])
    #pragma omp parallel for
    for (int s = 0; s < nr_subgrids; s++) {
        const idg::Metadata m  = metadata[s];
        const int time_offset  = (m.baseline_offset - baseline_offset_1) + m.time_offset;
        const int nr_timesteps = m.nr_timesteps;
        const int aterm_index  = m.aterm_index;
        const int station1     = m.baseline.station1;
        const int station2     = m.baseline.station2;
        const int x_coordinate = m.coordinate.x;
        const int y_coordinate = m.coordinate.y;
        const float w_offset_in_lambda = w_step_in_lambda * (m.coordinate.z + 0.5);

        // Compute the u, v and w offsets in wavelengths.
        const float u_offset = (x_coordinate + subgrid_size / 2 - grid_size / 2) * (2 * M_PI / image_size);
        const float v_offset = (y_coordinate + subgrid_size / 2 - grid_size / 2) * (2 * M_PI / image_size);
        const float w_offset = 2 * M_PI * w_offset_in_lambda;

        // Iterate all pixels in the subgrid.
        for (int y = 0; y < subgrid_size; y++) {
            for (int x = 0; x < subgrid_size; x++) {
                std::complex<float> pixels[NR_POLARIZATIONS];
                memset(pixels, 0, NR_POLARIZATIONS * sizeof(std::complex<float>));

                float l = compute_l(x, subgrid_size, image_size);
                float m = compute_m(y, subgrid_size, image_size);
                float n = compute_n(l, m);

                for (int time = 0; time < nr_timesteps; time++) {
                    float u = uvw[time_offset + time].u;
                    float v = uvw[time_offset + time].v;
                    float w = uvw[time_offset + time].w;

                    float phase_index = u * l + v * m + w * n;
                    float phase_offset = u_offset * l + v_offset * m + w_offset * n;

                    // Update the pixel for every channel.
                    for (int chan = 0; chan < nr_channels; chan++) {
                        float phase = phase_offset - (phase_index * wavenumbers[chan]);
                        std::complex<float> phasor = {cosf(phase), sinf(phase)};

                        // Update the pixel for every polarization.
                        size_t index = (time_offset + time) * nr_channels + chan;
                        for (int pol = 0; pol < NR_POLARIZATIONS; pol++) {
                            std::complex<float> visibility = visibilities[index * NR_POLARIZATIONS + pol];
                            pixels[pol] += visibility * phasor;
                        }
                    }
                }

                // Load the a-terms of both stations.
                int station1_index = (aterm_index * nr_stations + station1) * subgrid_size * subgrid_size * NR_POLARIZATIONS +
                                     y * subgrid_size * NR_POLARIZATIONS + x * NR_POLARIZATIONS;
                const std::complex<float> *aterm1_ptr = &aterms[station1_index];

                int station2_index = (aterm_index * nr_stations + station2) * subgrid_size * subgrid_size * NR_POLARIZATIONS +
                                     y * subgrid_size * NR_POLARIZATIONS + x * NR_POLARIZATIONS;
                const std::complex<float> *aterm2_ptr = &aterms[station2_index];

                apply_aterm_gridder(pixels, aterm1_ptr, aterm2_ptr);

                // Taper with the spheroidal and store the pixel in the subgrid.
                float sph = spheroidal[y * subgrid_size + x];
                for (int pol = 0; pol < NR_POLARIZATIONS; pol++) {
                    unsigned idx_subgrid = s * NR_POLARIZATIONS * subgrid_size * subgrid_size +
                                           pol * subgrid_size * subgrid_size + y * subgrid_size + x;
                    subgrid[idx_subgrid] = pixels[pol] * sph;
                }
            }
        }
    }
}
