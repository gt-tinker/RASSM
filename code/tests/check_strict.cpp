// check_strict: the kernel correctness checks must catch a real error and
// pass a correct (reassociated) result.
//
//   SpMM  (check_simple, spmm/simple.h)
//     - a CSR with a 4096-non-zero row, every row summed in a different
//       order from the reference (blocked partial sums, reversed), as a
//       tiled / vectorised kernel does                         -> must PASS
//     - the same with ONE non-zero of the 4096-long row dropped -> must FAIL
//       (a rule also requiring a 2% relative difference misses it; the test
//       prints what that old rule says)
//     - one output sign-flipped, NaN, +inf, a non-zero counted twice -> FAIL
//     Run with an all-positive dense operand ((i % 100) / 100, the hardest
//     case for one missing term) and with generate_dense's signed one.
//   SDDMM (are_equal / are_equal_multiset, Reader.h, with and without the
//          reference magnitudes recorded by sddmm_simple)
//     - reassociated result                                  -> 0 mismatches
//     - one dot-product term dropped from one non-zero       -> mismatch
//     - sign flip, NaN                                       -> mismatch
//     - multiset: permuted result -> 0; perturbed or NaN -> mismatch (and no
//       sort over NaN)
//   generate_dense: values in [-1, 1), signed, deterministic, and no two of
//     the first 4096 rows of a K = 32 operand equal ((i % 100) / 100 gives 25
//     distinct rows).
//
// The element type is double throughout (TYPE in config.h); the bound
// scales with eps(T), and at float a single dropped term of a 4096-long row
// is within the worst-case rounding bound, so it is not tested there.
//
// Build and run (from a configured build directory):
//   make check_strict && ./check_strict
//   ctest -R check_strict --output-on-failure      (or: make check)
// Exit status 0 = all checks behaved as expected.

#include "config.h"
#include "matrices/CSR.h"
#include "spmm/simple.h"
#include "sddmm/simple.h"
#include "Reader.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <set>
#include <utility>
#include <vector>

using T = double;
using I = int32_t;

static int failures = 0;

// NaN and infinity made at run time (strtod), not from numeric_limits
// constants: under -ffast-math (the GCC build's -Ofast) the compiler may treat
// a NaN or infinite constant as undefined and drop or replace the injection.
static T runtime_nan() { return (T) std::strtod("nan", nullptr); }
static T runtime_inf() { return (T) std::strtod("inf", nullptr); }

static void expect(bool cond, const char *what)
{
    std::printf("[%s] %s\n", cond ? "ok  " : "FAIL", what);
    std::fflush(stdout);
    if ( !cond ) { failures++; }
}

// --------------------------------------------------------------------------
// SpMM
// --------------------------------------------------------------------------

struct SpmmFixture {
    I nrows = 8, ncols = 8192, K = 32;
    I long_row = 3, long_len = 4096;
    std::vector<std::pair<I, I>> locs;
    std::vector<T> vals;
    CSR<T, I> *S = nullptr;
    T *B = nullptr;

    // positive_fill: the non-negative operand (i % 100) / 100, so with the
    // positive values every output is a sum of positive terms, the hardest
    // case for catching one missing term. Otherwise generate_dense's signed
    // fill.
    explicit SpmmFixture(bool positive_fill)
    {
        // Values in [0.1, 1): the long row's output is a sum of 4096 terms,
        // so one dropped term is a small relative change.
        uint64_t state = 12345;
        auto next = [&]() { state = splitmix64(state); return state; };
        for ( I r = 0; r < nrows; r++ ) {
            I len = (r == long_row) ? long_len : 5 + r;
            for ( I j = 0; j < len; j++ ) {
                locs.push_back({r, (I) ((r * 131 + j * 2) % ncols)});
                vals.push_back(0.1 + 0.9 * (double) (next() >> 11) / 9007199254740992.0);
            }
        }
        S = new CSR<T, I>(nrows, ncols, (I) locs.size(), locs.data(), vals.data());
        if ( positive_fill ) {
            B = (T *) alloc_aligned(sizeof(T) * (size_t) ncols * K);
            for ( size_t i = 0; i < (size_t) ncols * K; i++ ) { B[i] = (T) (i % 100) / 100; }
        } else {
            B = generate_dense<T, I>((size_t) ncols * K);
        }
    }
    ~SpmmFixture() { delete S; std::free(B); }

    // Output summed in a different association from spmm_simple: each row's
    // non-zeros in blocks of 7, blocks combined last to first, the way a
    // tiled or vectorised kernel reassociates. `skip` (a CSR position) is
    // left out, to model a kernel that loses one non-zero.
    std::vector<T> kernel(I skip = -1) const
    {
        std::vector<T> out((size_t) nrows * K, 0.0);
        for ( I r = 0; r < nrows; r++ ) {
            I lo = S->row_ptr[r], hi = S->row_ptr[r + 1];
            for ( I k = 0; k < K; k++ ) {
                std::vector<T> partial;
                for ( I b = lo; b < hi; b += 7 ) {
                    T acc = 0;
                    for ( I p = b; p < std::min(hi, b + 7); p++ ) {
                        if ( p == skip ) { continue; }
                        acc += S->vals[p] * B[(size_t) S->cols[p] * K + k];
                    }
                    partial.push_back(acc);
                }
                T sum = 0;
                for ( size_t q = partial.size(); q-- > 0; ) { sum += partial[q]; }
                out[(size_t) r * K + k] = sum;
            }
        }
        return out;
    }

    bool check(std::vector<T> &result) const
    {
        std::vector<T> ref((size_t) nrows * K, 0.0);
        return check_simple<T, I>(*S, B, ref.data(), K, result.data());
    }
};

static void test_spmm(bool positive_fill)
{
    SpmmFixture f(positive_fill);
    const char *fill = positive_fill ? "positive (i%100)/100 operand" : "hashed signed operand";
    std::printf("SpMM with the %s:\n", fill);

    std::vector<T> good = f.kernel();
    expect(f.check(good), "SpMM: reassociated correct result passes");

    // Drop one non-zero from the middle of the 4096-long row.
    I skip = f.S->row_ptr[f.long_row] + f.long_len / 2;
    std::vector<T> dropped = f.kernel(skip);
    expect(!f.check(dropped), "SpMM: one non-zero dropped from a 4096-non-zero row fails");

    // What the old rule (fail only if |diff| > bound AND |diff| / max > 2%)
    // would have said about the same result, for the record.
    {
        std::vector<T> ref((size_t) f.nrows * f.K, 0.0);
        spmm_simple(*f.S, f.B, ref.data(), f.K);
        bool old_rule_fails = false;
        for ( I k = 0; k < f.K; k++ ) {
            size_t ix = (size_t) f.long_row * f.K + k;
            double a = ref[ix], b = dropped[ix];
            double diff = std::fabs(a - b), scale = std::max(std::fabs(a), std::fabs(b));
            if ( diff > 1e-9 && scale > 0 && diff / scale > 0.02 ) { old_rule_fails = true; }
        }
        std::printf("       (the old 2%%-relative rule would have %s the dropped non-zero)\n",
                    old_rule_fails ? "caught" : "PASSED");
    }

    std::vector<T> flipped = good;
    // An element whose reference is clearly non-zero.
    size_t ix = (size_t) f.long_row * f.K + 1;
    flipped[ix] = -flipped[ix];
    expect(std::fabs(good[ix]) > 1e-6 && !f.check(flipped), "SpMM: one sign-flipped output fails");

    std::vector<T> nan_out = good;
    nan_out[5] = runtime_nan();
    expect(!f.check(nan_out), "SpMM: a NaN output fails");

    std::vector<T> inf_out = good;
    inf_out[7] = runtime_inf();
    expect(!f.check(inf_out), "SpMM: an infinite output fails");

    // A duplicated non-zero (counted twice) on a short row.
    std::vector<T> dup = good;
    I p = f.S->row_ptr[0];
    for ( I k = 0; k < f.K; k++ ) {
        dup[(size_t) 0 * f.K + k] += f.S->vals[p] * f.B[(size_t) f.S->cols[p] * f.K + k];
    }
    expect(!f.check(dup), "SpMM: a non-zero counted twice fails");
}

// --------------------------------------------------------------------------
// SDDMM
// --------------------------------------------------------------------------

static void test_sddmm()
{
    const I nrows = 300, ncols = 400, K = 64;
    std::vector<std::pair<I, I>> locs;
    std::vector<T> vals;
    uint64_t state = 777;
    auto next = [&]() { state = splitmix64(state); return state; };
    for ( I r = 0; r < nrows; r++ ) {
        for ( I j = 0; j < 1 + (I) (next() % 20); j++ ) {
            locs.push_back({r, (I) (next() % ncols)});
            // signed values, some large, so absolute floors alone would not do
            double v = ((double) (next() >> 11) / 9007199254740992.0 - 0.5) * ((r % 10 == 0) ? 1e4 : 2.0);
            vals.push_back(v);
        }
    }
    CSR<T, I> S(nrows, ncols, (I) locs.size(), locs.data(), vals.data());
    const I nnz = S.nnzs;

    T *D1 = generate_dense<T, I>((size_t) ncols * K);
    T *D2 = generate_dense<T, I>((size_t) nrows * K);

    std::vector<T> ref(nnz, 0.0);
    std::vector<double> absacc(nnz, 0.0);
    sddmm_simple(S, D1, D2, ref.data(), K, absacc.data());
    const double nterms = K + 1;

    // "Kernel": scale first, sum k in reverse, in two halves.
    auto kernel = [&](I skip_ptr, I skip_k) {
        std::vector<T> out(nnz, 0.0);
        for ( I r = 0; r < nrows; r++ ) {
            for ( I p = S.row_ptr[r]; p < S.row_ptr[r + 1]; p++ ) {
                T lo = 0, hi = 0;
                for ( I k = K - 1; k >= 0; k-- ) {
                    if ( p == skip_ptr && k == skip_k ) { continue; }
                    T t = S.vals[p] * D1[(size_t) S.cols[p] * K + k] * D2[(size_t) r * K + k];
                    if ( k < K / 2 ) { lo += t; } else { hi += t; }
                }
                out[p] = hi + lo;
            }
        }
        return out;
    };

    std::vector<T> good = kernel(-1, -1);
    expect(are_equal(ref.data(), good.data(), nnz, absacc.data(), nterms) == 0,
           "SDDMM are_equal (rounding bound): reassociated result passes");
    expect(are_equal(ref.data(), good.data(), nnz) == 0,
           "SDDMM are_equal (no magnitudes): reassociated result passes");

    // Drop one product term from a non-zero with a large value.
    I victim = S.row_ptr[10];
    std::vector<T> dropped = kernel(victim, 5);
    expect(are_equal(ref.data(), dropped.data(), nnz, absacc.data(), nterms) == 1,
           "SDDMM are_equal (rounding bound): one dropped dot-product term fails");
    expect(are_equal(ref.data(), dropped.data(), nnz) == 1,
           "SDDMM are_equal (no magnitudes): one dropped dot-product term fails");

    std::vector<T> flipped = good;
    flipped[victim] = -flipped[victim];
    expect(std::fabs(good[victim]) > 1e-6 && are_equal(ref.data(), flipped.data(), nnz, absacc.data(), nterms) == 1,
           "SDDMM are_equal: a sign flip fails");

    std::vector<T> nan_out = good;
    nan_out[3] = runtime_nan();
    expect(are_equal(ref.data(), nan_out.data(), nnz, absacc.data(), nterms) == 1
           && are_equal(ref.data(), nan_out.data(), nnz) == 1,
           "SDDMM are_equal: a NaN output fails");

    // Multiset: a permutation of a correct result passes.
    std::vector<T> perm(good.rbegin(), good.rend());
    expect(are_equal_multiset(ref.data(), perm.data(), nnz, absacc.data(), nterms) == 0,
           "SDDMM are_equal_multiset (rounding bound): permuted correct result passes");
    expect(are_equal_multiset(ref.data(), perm.data(), nnz) == 0,
           "SDDMM are_equal_multiset (no magnitudes): permuted correct result passes");

    std::vector<T> perm_dropped(dropped.rbegin(), dropped.rend());
    expect(are_equal_multiset(ref.data(), perm_dropped.data(), nnz, absacc.data(), nterms) > 0,
           "SDDMM are_equal_multiset: one dropped dot-product term fails");

    std::vector<T> perm_nan = perm;
    perm_nan[0] = runtime_nan();
    perm_nan[nnz / 2] = runtime_nan();
    expect(are_equal_multiset(ref.data(), perm_nan.data(), nnz, absacc.data(), nterms) == 2,
           "SDDMM are_equal_multiset: NaN outputs counted, not sorted");

    std::free(D1);
    std::free(D2);
}

// --------------------------------------------------------------------------
// generate_dense
// --------------------------------------------------------------------------

static void test_dense_fill()
{
    const size_t K = 32, rows = 4096, n = K * rows;
    T *a = generate_dense<T, I>(n);
    T *b = generate_dense<T, I>(n);

    bool in_range = true, same = true;
    size_t negative = 0;
    for ( size_t i = 0; i < n; i++ ) {
        in_range = in_range && a[i] >= -1.0 && a[i] < 1.0;
        same = same && a[i] == b[i];
        negative += a[i] < 0;
    }
    expect(in_range, "generate_dense: values in [-1, 1)");
    expect(same, "generate_dense: deterministic");
    expect(negative > n / 3 && negative < 2 * n / 3, "generate_dense: signed (about half negative)");

    std::set<std::vector<T>> distinct;
    for ( size_t r = 0; r < rows; r++ ) { distinct.insert(std::vector<T>(a + r * K, a + (r + 1) * K)); }
    expect(distinct.size() == rows, "generate_dense: all 4096 rows distinct at K = 32");

    // float and double builds see the same operands.
    float *af = generate_dense<float, I>(K);
    bool same_width = true;
    for ( size_t i = 0; i < K; i++ ) { same_width = same_width && (double) af[i] == a[i]; }
    expect(same_width, "generate_dense: same values at float and double");
    std::free(af);

    std::free(a);
    std::free(b);
}

int main()
{
    test_spmm(true);
    test_spmm(false);
    test_sddmm();
    test_dense_fill();
    if ( failures ) {
        std::printf("check_strict: %d FAILED\n", failures);
        return EXIT_FAILURE;
    }
    std::printf("check_strict: all passed\n");
    return EXIT_SUCCESS;
}
