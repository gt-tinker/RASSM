#ifndef SDDMM_SIMPLE_H
#define SDDMM_SIMPLE_H

#include <cstddef>

#include "matrices/CSR.h"
#include "utils/util.h"

// Serial reference SDDMM: O[ptr] = S[ptr] * (D1[col] . D2[row]). O must be
// zeroed by the caller.
//
// `absacc`, when given (one double per non-zero, zeroed by the caller),
// receives |S[ptr]| * sum_k |D1[col][k] * D2[row][k]|: the magnitude the
// element summed through. With nterms = K + 1 (K products summed, then one
// scaling), are_equal / are_equal_multiset (Reader.h) turn it into the same
// rounding bound check_simple uses for SpMM (see config.h).
template <typename T, typename ITYPE>
long long sddmm_simple(CSR<T, ITYPE> &S, T *D1, T *D2, T *O, ITYPE K, double *absacc = nullptr)
{
    long long start_cycle = readTSC();
    for ( ITYPE i = 0; i < S.nrows; i++ ) {
        ITYPE row_start = S.row_ptr[i];
        ITYPE row_end = S.row_ptr[i + 1];
        // size_t offsets: rows (or columns) x K overflows int32 at 8.4M
        // rows and K = 256.
        const size_t d2_off = (size_t) i * (size_t) K;

        for ( ITYPE ptr = row_start; ptr < row_end; ptr++ ) {
            const size_t d1_off = (size_t) S.cols[ptr] * (size_t) K;
            double mag = 0.0;
            for ( ITYPE k = 0; k < K; k++ ) {
                T term = D1[d1_off + k] * D2[d2_off + k];
                O[ptr] += term;
                if ( absacc ) { mag += (double) (term < 0 ? -term : term); }
            }
            O[ptr] *= S.vals[ptr];
            if ( absacc ) {
                double v = (double) S.vals[ptr];
                absacc[ptr] = (v < 0 ? -v : v) * mag;
            }
        }
    }

    long long end_cycle = readTSC();
    return (end_cycle - start_cycle);
}

template <typename T, typename ITYPE>
long long sddmm_simple_parallel(CSR<T, ITYPE> &S, T *D1, T *D2, CSR<T, ITYPE> &O, ITYPE K, ITYPE chunk_size)
{
    long long start_cycle = readTSC();

    // First loop does the dot product of the dense matrices
    #pragma omp parallel for schedule(OMP_SCHEDULE, chunk_size)
    for ( ITYPE i = 0; i < S.nrows; i++ ) {
        ITYPE row_start = S.row_ptr[i];
        ITYPE row_end = S.row_ptr[i + 1];

        for ( ITYPE ptr = row_start; ptr < row_end; ptr++ ) {
            for ( ITYPE k = 0; k < K; k++ ) {
                O.vals[ptr] += D1[i * K + k] * D2[ (S.cols[ptr] * K) + k];
            }
        }
    }

    // Second loop does the scaling by the sparse input
    #pragma omp parallel for schedule(OMP_SCHEDULE, chunk_size)
    for ( ITYPE i = 0; i < S.nrows; i++ ) {
        ITYPE row_start = S.row_ptr[i];
        ITYPE row_end = S.row_ptr[i + 1];
        for ( ITYPE ptr = row_start; ptr < row_end; ptr++ ) {
            O.vals[ptr] *= S.vals[ptr];
        }
    }

    long long end_cycle = readTSC();
    return (end_cycle - start_cycle);
}

#endif // SDMM_SIMPLE_H

