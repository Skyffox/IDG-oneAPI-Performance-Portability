// Compare the subgrids produced by every implementation and machine with the reference subgrids of the i5.
//
// Usage: ./run-compare [output directory]   (default: output/)
// The output directory holds <implementation>/<machine>.txt files with one complex number "(re,im)" per line.
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "../common/parameters.h"

namespace {

constexpr int ARRAY_SIZE = NR_SUBGRIDS * NR_CORRELATIONS * SUBGRID_SIZE * SUBGRID_SIZE;

// The subgrids of the i5 reference run are the ground truth for every comparison.
const std::string GROUND_TRUTH_MACHINE = "i5";
const std::vector<std::string> MACHINES = {"i5", "gold", "platinum", "gen9", "gen9cpu", "iris", "iriscpu"};
const std::vector<std::string> IMPLEMENTATIONS = {"reference", "buffer", "implicit"};

using Subgrids = std::vector<std::complex<float>>;


// Print the error of a set of subgrids against the reference subgrids and whether it is within tolerance.
//
// The error is the root mean square difference over all non-zero reference pixels, with the real and imaginary
// parts scaled by the largest real and imaginary reference value (or by 1 if that is larger).
void print_accuracy(const Subgrids &subgrid, const Subgrids &subgrid_ref)
{
    float r_max = 1;
    float i_max = 1;
    for (int index = 0; index < ARRAY_SIZE; index++) {
        r_max = std::max(r_max, subgrid_ref[index].real());
        i_max = std::max(i_max, subgrid_ref[index].imag());
    }

    // The pixels are visited per subgrid in (y, x, correlation) order; keep that order, because it determines how
    // rounding errors accumulate in the sums.
    double r_error = 0.0;
    double i_error = 0.0;
    int nnz = 0;
    for (int s = 0; s < NR_SUBGRIDS; s++) {
        for (int y = 0; y < SUBGRID_SIZE; y++) {
            for (int x = 0; x < SUBGRID_SIZE; x++) {
                for (int c = 0; c < NR_CORRELATIONS; c++) {
                    int index = s * NR_CORRELATIONS * SUBGRID_SIZE * SUBGRID_SIZE + c * SUBGRID_SIZE * SUBGRID_SIZE +
                                y * SUBGRID_SIZE + x;
                    if (std::abs(subgrid_ref[index]) > 0.0f) {
                        double r_diff = subgrid_ref[index].real() - subgrid[index].real();
                        double i_diff = subgrid_ref[index].imag() - subgrid[index].imag();
                        nnz++;
                        r_error += (r_diff * r_diff) / r_max;
                        i_error += (i_diff * i_diff) / i_max;
                    }
                }
            }
        }
    }
    printf("r_error: %f\n", r_error);
    printf("i_error: %f\n", i_error);
    printf("r_max: %f\n", r_max);
    printf("i_max: %f\n", i_max);
    printf("nnz: %d\n", nnz);

    r_error /= fmax(1, nnz);
    i_error /= fmax(1, nnz);

    float grid_error = sqrt(r_error + i_error);

    float tolerance = GRID_SIZE * GRID_SIZE * std::numeric_limits<float>::epsilon();
    if (grid_error < tolerance) {
        std::cout << "Gridding test PASSED!" << std::endl;
    } else {
        std::cout << "Gridding test FAILED!" << std::endl;
    }

    std::cout << "grid_error = " << std::scientific << grid_error << std::defaultfloat << std::endl;
    std::cout << std::endl;
}

// Read subgrids from a file with one complex number per line. Missing values are left at zero.
Subgrids read_subgrids(const std::string &path)
{
    Subgrids subgrids(ARRAY_SIZE);

    std::ifstream file(path);
    if (!file.is_open()) {
        std::cerr << "Warning: cannot open " << path << "; its subgrids are taken to be zero." << std::endl;
        return subgrids;
    }

    std::string line;
    for (int i = 0; i < ARRAY_SIZE && std::getline(file, line); i++) {
        std::istringstream stream(line);
        stream >> subgrids[i];
    }
    return subgrids;
}

}  // namespace


int main(int argc, char **argv)
{
    std::string output_dir = argc > 1 ? argv[1] : "output/";
    if (output_dir.empty() || output_dir.back() != '/') {
        output_dir += '/';
    }

    const Subgrids ground_truth = read_subgrids(output_dir + "reference/" + GROUND_TRUTH_MACHINE + ".txt");

    for (const std::string &implementation : IMPLEMENTATIONS) {
        for (const std::string &machine : MACHINES) {
            // The ground truth itself needs no comparison.
            if (implementation == "reference" && machine == GROUND_TRUTH_MACHINE) {
                continue;
            }
            std::cout << "Compare " << machine << " " << implementation << " with " << GROUND_TRUTH_MACHINE
                      << " reference subgrids:" << std::endl;
            print_accuracy(read_subgrids(output_dir + implementation + "/" + machine + ".txt"), ground_truth);
        }
        std::cout << "--------------------------------------------------------------------------------------\n" << std::endl;
    }

    return EXIT_SUCCESS;
}
