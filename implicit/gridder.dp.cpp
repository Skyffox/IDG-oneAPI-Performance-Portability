#include "gridder.h"

#include "../common/kernel_math.h"

using namespace sycl;


void kernel_gridder_empty(
    queue                q,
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
    std::complex<float> *subgrid)
{
    // The time offsets are relative to the first subgrid.
    const int baseline_offset_1 = metadata[0][0];

    // Iterate all subgrids, but only load their metadata.
    q.submit([&](handler &h) {
        h.parallel_for(nr_subgrids, [=](id<1> s) {
            const Metadata m           = metadata[s];
            const int time_offset      = (m[0] - baseline_offset_1) + m[1];
            const int nr_timesteps     = m[2];
            const int aterm_index      = m[3];
            const int station1         = m[4];
            const int station2         = m[5];
            const int x_coordinate     = m[6];
            const int y_coordinate     = m[7];
            const float w_offset_in_lambda = w_step_in_lambda * (m[8] + 0.5);
        });
    });
    q.wait();
}


void kernel_gridder(
    queue                q,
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
    std::complex<float> *subgrid)
{
    // The time offsets are relative to the first subgrid.
    const int baseline_offset_1 = metadata[0][0];

    // Iterate all subgrids.
    q.submit([&](handler &h) {
        h.parallel_for(nr_subgrids, [=](id<1> s) {
            const Metadata m           = metadata[s];
            const int time_offset      = (m[0] - baseline_offset_1) + m[1];
            const int nr_timesteps     = m[2];
            const int aterm_index      = m[3];
            const int station1         = m[4];
            const int station2         = m[5];
            const int x_coordinate     = m[6];
            const int y_coordinate     = m[7];
            const float w_offset_in_lambda = w_step_in_lambda * (m[8] + 0.5);

            // Compute the u, v and w offsets in wavelengths.
            const float u_offset = (x_coordinate + subgrid_size / 2 - grid_size / 2) * (2 * M_PI / image_size);
            const float v_offset = (y_coordinate + subgrid_size / 2 - grid_size / 2) * (2 * M_PI / image_size);
            const float w_offset = 2 * M_PI * w_offset_in_lambda;

            // Iterate all pixels in the subgrid.
            for (int y = 0; y < subgrid_size; y++) {
                for (int x = 0; x < subgrid_size; x++) {
                    Matrix2x2 pixels;

                    float l = compute_l(x, subgrid_size, image_size);
                    float m = compute_m(y, subgrid_size, image_size);
                    float n = compute_n(l, m);

                    for (int time = 0; time < nr_timesteps; time++) {
                        float u_point = u[time_offset + time];
                        float v_point = v[time_offset + time];
                        float w_point = w[time_offset + time];

                        float phase_index = u_point * l + v_point * m + w_point * n;
                        float phase_offset = u_offset * l + v_offset * m + w_offset * n;

                        // Update the pixel for every channel.
                        for (int chan = 0; chan < nr_channels; chan++) {
                            float phase = phase_offset - (phase_index * wavenumbers[chan]);
                            std::complex<float> phasor = {cosf(phase), sinf(phase)};

                            // Update the pixel for every polarization.
                            size_t index = (time_offset + time) * nr_channels + chan;
                            for (int pol = 0; pol < NR_POLARIZATIONS; pol++) {
                                std::complex<float> visibility = visibilities[index][pol];
                                pixels[pol] += visibility * phasor;
                            }
                        }
                    }

                    // Load the a-terms of both stations.
                    int station1_index = (aterm_index * nr_stations + station1) * subgrid_size * subgrid_size +
                                         y * subgrid_size + x;
                    const Matrix2x2 aterm1 = aterms[station1_index];

                    int station2_index = (aterm_index * nr_stations + station2) * subgrid_size * subgrid_size +
                                         y * subgrid_size + x;
                    const Matrix2x2 aterm2 = aterms[station2_index];

                    apply_aterm_gridder(pixels, aterm1, aterm2);

                    // Taper with the spheroidal and store the pixel in the subgrid.
                    float sph = spheroidal[y * subgrid_size + x];
                    for (int pol = 0; pol < NR_POLARIZATIONS; pol++) {
                        unsigned idx_subgrid = s * NR_POLARIZATIONS * subgrid_size * subgrid_size +
                                               pol * subgrid_size * subgrid_size + y * subgrid_size + x;
                        subgrid[idx_subgrid] = pixels[pol] * sph;
                    }
                }
            }
        });
    });
    q.wait();
}
