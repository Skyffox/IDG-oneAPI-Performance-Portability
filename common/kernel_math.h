// Pixel and 2x2 matrix helpers used inside the SYCL gridder kernels.
#pragma once

#include <array>
#include <cmath>
#include <complex>

#include "parameters.h"

// The four polarizations (xx, xy, yx, yy) of a pixel, visibility or a-term, as a row-major 2x2 matrix.
using Matrix2x2 = std::array<std::complex<float>, NR_POLARIZATIONS>;


// Return the l coordinate of pixel column x in a subgrid.
inline float compute_l(int x, int subgrid_size, float image_size)
{
    return (x + 0.5 - (subgrid_size / 2)) * image_size / subgrid_size;
}

// Return the m coordinate of pixel row y in a subgrid.
inline float compute_m(int y, int subgrid_size, float image_size)
{
    return compute_l(y, subgrid_size, image_size);
}

// Return n = 1 - sqrt(1 - l^2 - m^2), evaluated so that it stays accurate for small l and m.
inline float compute_n(float l, float m)
{
    const float tmp = (l * l) + (m * m);
    return tmp > 1.0 ? 1.0 : tmp / (1.0f + sqrtf(1.0f - tmp));
}

// c = a * b
inline void matmul(const Matrix2x2 a, const Matrix2x2 b, Matrix2x2 &c)
{
    c[0]  = a[0] * b[0];
    c[1]  = a[0] * b[1];
    c[2]  = a[2] * b[0];
    c[3]  = a[2] * b[1];
    c[0] += a[1] * b[2];
    c[1] += a[1] * b[3];
    c[2] += a[3] * b[2];
    c[3] += a[3] * b[3];
}

// b = the element-wise complex conjugate of a
inline void conjugate(const Matrix2x2 a, Matrix2x2 &b)
{
    for (unsigned i = 0; i < 4; i++) {
        b[i] = std::conj(a[i]);
    }
}

// b = the transpose of a
inline void transpose(const Matrix2x2 a, Matrix2x2 &b)
{
    b[0] = a[0];
    b[1] = a[2];
    b[2] = a[1];
    b[3] = a[3];
}

// b = the conjugate transpose of a
inline void hermitian(const Matrix2x2 a, Matrix2x2 &b)
{
    Matrix2x2 temp;
    conjugate(a, temp);
    transpose(temp, b);
}

// Apply the a-terms of both stations to a pixel: P = A1^H * P * A2.
inline void apply_aterm_gridder(Matrix2x2 &pixels, const Matrix2x2 aterm1, const Matrix2x2 aterm2)
{
    Matrix2x2 aterm1_h;
    hermitian(aterm1, aterm1_h);

    Matrix2x2 temp;
    matmul(aterm1_h, pixels, temp);
    matmul(temp, aterm2, pixels);
}
