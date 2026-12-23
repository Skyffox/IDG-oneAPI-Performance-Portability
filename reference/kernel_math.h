// Pixel and 2x2 matrix helpers used inside the reference gridder kernel.
#pragma once

#include <cmath>

#include "../common/parameters.h"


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

// c = a * b, for row-major 2x2 matrices.
template <typename T>
inline void matmul(const T *a, const T *b, T *c)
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

// b = the element-wise complex conjugate of a, by negating the imaginary part of each of the four elements.
template <typename T>
inline void conjugate(const T *a, T *b)
{
    float s[8] = {1, -1, 1, -1, 1, -1, 1, -1};
    float *a_ptr = (float *) a;
    float *b_ptr = (float *) b;

    for (unsigned i = 0; i < 8; i++) {
        b_ptr[i] = s[i] * a_ptr[i];
    }
}

// b = the transpose of a
template <typename T>
inline void transpose(const T *a, T *b)
{
    b[0] = a[0];
    b[1] = a[2];
    b[2] = a[1];
    b[3] = a[3];
}

// b = the conjugate transpose of a
template <typename T>
inline void hermitian(const T *a, T *b)
{
    T temp[4];
    conjugate(a, temp);
    transpose(temp, b);
}

// Apply the a-terms of both stations to a pixel: P = A1^H * P * A2.
template <typename T>
inline void apply_aterm_gridder(T *pixels, const T *aterm1, const T *aterm2)
{
    T aterm1_h[4];
    hermitian(aterm1, aterm1_h);

    T temp[4];
    matmul(aterm1_h, pixels, temp);
    matmul(temp, aterm2, pixels);
}
