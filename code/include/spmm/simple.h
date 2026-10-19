#ifndef SPMM_SIMPLE_H
#define SPMM_SIMPLE_H

#include "config.h"
#include "matrices/CSR.h"
#include "utils/util.h"

#include <type_traits>
#include <cmath>
#include <vector>
#include <limits>

// Reference sparse-dense matrix multiplication, the baseline every kernel is
// checked against.
//
// `absacc`, when given, receives the sum of |term| per output element and
// `nterms` the count. The error a correct kernel may accumulate is bounded by
// the magnitude it summed through, not by the magnitude it ended on, so these
// are what check_simple's tolerance is built from.
template <typename T, typename ITYPE>
void spmm_simple(CSR<T, ITYPE> &S, T *I, T *O, ITYPE feature,
                 double *absacc = nullptr, ITYPE *nterms = nullptr)
{
    // Parallel over rows; each row is summed in CSR order, so the reference
    // values do not depend on the thread count.
    #pragma omp parallel for schedule(dynamic, 64)
    for ( ITYPE row = 0; row < S.nrows; row++ ) {
        ITYPE row_start = S.row_ptr[row];
        ITYPE row_end = S.row_ptr[row + 1];
        if ( nterms ) { nterms[row] = row_end - row_start; }
        for ( ITYPE ptr = row_start; ptr < row_end; ptr++ ) {
            ITYPE col = S.cols[ptr];
            // size_t offsets: rows (or columns) x feature overflows int32 at
            // 8.4M rows and K = 256.
            const size_t in_off  = (size_t) col * (size_t) (feature + PADDING_B);
            const size_t out_off = (size_t) row * (size_t) (feature + PADDING_C);
            for ( ITYPE k = 0; k < feature; k++ ) {
                T term = I[in_off + k] * S.vals[ptr];
                O[ out_off + k ] += term;
                if ( absacc ) {
                    absacc[ out_off + k ] += (double) (term < 0 ? -term : term);
                }
            }
        }
    }
}

#define PRINT_DIFFERENCE
// Compare a kernel's output `to_check` against spmm_simple, computed here into
// `O` (which the caller zeroes). An element fails when either value is NaN or
// infinite, or when
//     |O - to_check| > max( CHECK_ROUNDING_FACTOR * eps(T) * nterms * absacc,
//                           CHECK_ABS_TOLERANCE )
// with nterms the row's non-zero count and absacc the sum of |term| the
// element summed through (see config.h). That bound is the worst-case
// rounding error of any summation order, so a correct kernel always passes
// and a dropped or duplicated non-zero or a wrong column fails.
template <typename T, typename ITYPE>
bool check_simple(CSR<T, ITYPE> &S, T *I, T *O, ITYPE feature, T *to_check, bool early_terminate = true)
{
    std::vector<double> absacc((size_t) S.nrows * (size_t) (feature + PADDING_C), 0.0);
    std::vector<ITYPE>  nterms((size_t) S.nrows, 0);
    spmm_simple(S, I, O, feature, absacc.data(), nterms.data());

    print_status("Checking against output of spmm_simple\n");

    const double eps = (double) std::numeric_limits<T>::epsilon();
    ITYPE num_differences = 0;

    for ( ITYPE i = 0; i < S.nrows; i++ ) {
        for ( ITYPE j = 0; j < feature; j++ ) {
            size_t index = ((size_t) i * (size_t) (feature + PADDING_C)) + (size_t) j;
            T a = O[index];
            T b = to_check[index];

            // Reject NaN and infinity explicitly (a bit test, which -Ofast
            // cannot fold away): `diff > bound` below is false for NaN.
            if ( !is_finite_value(a) || !is_finite_value(b) ) {
                #ifdef PRINT_DIFFERENCE
                    std::cerr << "Non-finite at (" << i << "," << j << ") " << a << " " << b << std::endl;
                #endif
                num_differences++;
                if ( early_terminate ) { return false; }
                continue;
            }

            // Signed values, so a sign flip fails.
            double diff = (double) a - (double) b;
            if ( diff < 0 ) { diff = -diff; }

            double bound = CHECK_ROUNDING_FACTOR * eps * (double) nterms[i] * absacc[index];
            if ( bound < CHECK_ABS_TOLERANCE ) { bound = CHECK_ABS_TOLERANCE; }

            if ( diff > bound ) {
                #ifdef PRINT_DIFFERENCE
                    std::cerr << "Difference at (" << i << "," << j << ") " << O[index] << " " << to_check[index]
                              << " |diff| " << diff << " > bound " << bound << std::endl;
                #endif
                num_differences++;

                if ( early_terminate ) {
                    return false;
                }
            }
        }
    }

    return (num_differences == 0);
}

#endif // SPMM_SIMPLE_H
