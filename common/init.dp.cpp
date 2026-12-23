#include "init.h"

#include <cmath>
#include <cstdlib>

namespace {

constexpr double SPEED_OF_LIGHT = 299792458.0;

// Return a uniformly distributed random number in [0, 1].
double random_fraction()
{
    return (double) rand() / (double) (RAND_MAX);
}

}  // namespace


void initialize_uvw(float *u_arr, float *v_arr, float *w_arr)
{
    for (unsigned bl = 0; bl < NR_BASELINES; bl++) {
        // Every baseline traces an ellipse with random radii.
        float radius_u = (GRID_SIZE / 2) + random_fraction() * (GRID_SIZE / 2);
        float radius_v = (GRID_SIZE / 2) + random_fraction() * (GRID_SIZE / 2);

        for (unsigned t = 0; t < NR_TIMESTEPS; t++) {
            float angle = (t + 0.5) / (360.0f / NR_TIMESTEPS);
            float u = radius_u * cos(angle * M_PI);
            float v = radius_v * sin(angle * M_PI);
            float w = 0;

            u_arr[bl * NR_TIMESTEPS + t] = u;
            v_arr[bl * NR_TIMESTEPS + t] = v;
            w_arr[bl * NR_TIMESTEPS + t] = w;
        }
    }
}

void initialize_frequencies(double *frequencies)
{
    const unsigned int start_frequency = 150e6;
    const float frequency_increment = 0.7e6;
    for (unsigned i = 0; i < NR_CHANNELS; i++) {
        double frequency = start_frequency + frequency_increment * i;
        frequencies[i] = frequency;
    }
}

void initialize_wavenumbers(const double *frequencies, float *wavenumbers)
{
    for (unsigned i = 0; i < NR_CHANNELS; i++) {
        wavenumbers[i] = 2 * M_PI * frequencies[i] / SPEED_OF_LIGHT;
    }
}

void initialize_visibilities(const double *frequencies, const float *u_coordinates, const float *v_coordinates,
                             Polarizations *visibilities)
{
    // A single point source at (l, m) with unit amplitude.
    float x_offset = 0.6 * GRID_SIZE;
    float y_offset = 0.7 * GRID_SIZE;
    float amplitude = 1.0f;
    float l = x_offset * IMAGE_SIZE / GRID_SIZE;
    float m = y_offset * IMAGE_SIZE / GRID_SIZE;

    for (unsigned bl = 0; bl < NR_BASELINES; bl++) {
        for (unsigned time = 0; time < NR_TIMESTEPS; time++) {
            for (unsigned chan = 0; chan < NR_CHANNELS; chan++) {
                float u = (frequencies[chan] / SPEED_OF_LIGHT) * u_coordinates[bl * NR_TIMESTEPS + time];
                float v = (frequencies[chan] / SPEED_OF_LIGHT) * v_coordinates[bl * NR_TIMESTEPS + time];

                std::complex<float> value = amplitude * exp(std::complex<float>(0, -2 * M_PI * (u * l + v * m)));

                std::complex<float> xx(value * 1.01f);
                std::complex<float> xy(value * 1.02f);
                std::complex<float> yx(value * 1.03f);
                std::complex<float> yy(value * 1.04f);

                visibilities[bl * NR_TIMESTEPS * NR_CHANNELS + time * NR_CHANNELS + chan] = {xx, xy, yx, yy};
            }
        }
    }
}

void initialize_baselines(StationPair *stations)
{
    unsigned bl = 0;
    for (unsigned station1 = 0; station1 < NR_STATIONS; station1++) {
        for (unsigned station2 = station1 + 1; station2 < NR_STATIONS; station2++) {
            if (bl >= NR_BASELINES) {
                break;
            }
            stations[bl][0] = station1;
            stations[bl][1] = station2;
            bl++;
        }
    }
}

void initialize_spheroidal(float *spheroidal)
{
    for (unsigned y = 0; y < SUBGRID_SIZE; y++) {
        float tmp_y = fabs(-1 + y * 2.0f / float(SUBGRID_SIZE));
        for (unsigned x = 0; x < SUBGRID_SIZE; x++) {
            float tmp_x = fabs(-1 + x * 2.0f / float(SUBGRID_SIZE));
            spheroidal[y * SUBGRID_SIZE + x] = tmp_y * tmp_x;
        }
    }
}

void initialize_aterms(const float *spheroidal, Polarizations *aterms)
{
    for (unsigned ts = 0; ts < NR_TIMESLOTS; ts++) {
        for (unsigned station = 0; station < NR_STATIONS; station++) {
            for (unsigned y = 0; y < SUBGRID_SIZE; y++) {
                for (unsigned x = 0; x < SUBGRID_SIZE; x++) {
                    float scale = 0.8 + (random_fraction() * 0.4);
                    float value = spheroidal[y * SUBGRID_SIZE + x] * scale;

                    std::complex<float> xx = std::complex<float>(value + 0.1, -0.1);
                    std::complex<float> xy = std::complex<float>(value - 0.2,  0.1);
                    std::complex<float> yx = std::complex<float>(value - 0.2,  0.1);
                    std::complex<float> yy = std::complex<float>(value + 0.1, -0.1);

                    aterms[ts * NR_STATIONS * SUBGRID_SIZE * SUBGRID_SIZE + station * SUBGRID_SIZE * SUBGRID_SIZE +
                           y * SUBGRID_SIZE + x] = {xx, xy, yx, yy};
                }
            }
        }
    }
}

void initialize_metadata(const StationPair *stations, Metadata *metadata)
{
    for (auto bl = 0; bl < NR_BASELINES; bl++) {
        for (auto ts = 0; ts < NR_TIMESLOTS; ts++) {
            int baseline_offset = 0;
            int time_offset = bl * NR_TIMESLOTS * NR_TIMESTEPS_SUBGRID + ts * NR_TIMESTEPS_SUBGRID;
            int aterm_index = 0;  // Every timeslot uses the same a-term.

            int x = random_fraction() * GRID_SIZE;
            int y = random_fraction() * GRID_SIZE;
            // The original IDG Coordinate struct has a z coordinate that is never initialised; it is taken to be 0.
            int z = 0;

            // Layout: baseline offset, time offset, nr of timesteps, a-term index, station 1, station 2, x, y, z.
            Metadata m = {baseline_offset, time_offset, (int) NR_TIMESTEPS_SUBGRID, aterm_index,
                          stations[bl][0], stations[bl][1], x, y, z};
            metadata[bl * NR_TIMESLOTS + ts] = m;
        }
    }
}

void initialize_subgrids(std::complex<float> *subgrid)
{
    for (unsigned s = 0; s < NR_SUBGRIDS; s++) {
        for (unsigned y = 0; y < SUBGRID_SIZE; y++) {
            for (unsigned x = 0; x < SUBGRID_SIZE; x++) {
                for (unsigned c = 0; c < NR_CORRELATIONS; c++) {
                    std::complex<float> pixel_value(
                        ((y * SUBGRID_SIZE + x + 1) / ((float) 100 * SUBGRID_SIZE * SUBGRID_SIZE)),
                        (c / 10.0f));

                    subgrid[s * NR_CORRELATIONS * SUBGRID_SIZE * SUBGRID_SIZE + c * SUBGRID_SIZE * SUBGRID_SIZE +
                            y * SUBGRID_SIZE + x] = pixel_value;
                }
            }
        }
    }
}
