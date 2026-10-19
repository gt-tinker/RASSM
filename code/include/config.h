#ifndef CONFIG_H
#define CONFIG_H

#include <cstdint>
#include <cstddef>
#include <cstring>
#include <map>
#include <string>

using ITYPE = int32_t;
// using ITYPE = int64_t;
using TYPE = double;

#if defined(__x86_64__) || defined(__i386__)
    #ifdef INTEL_COMPILER
        #include <immintrin.h>
        /* Instruction definition for manually vectorized code */
        // AVX512 instructions
        #define rtype512 __m512d
        #define vload512 _mm512_load_pd
        #define vstore512 _mm512_store_pd
        #define vfma512 _mm512_fmadd_pd
        #define vset512 _mm512_set1_pd

        // AVX2 instructions
        #define rtype __m256d
        #define vload _mm256_loadu_pd

        // #define vstore _mm256_store_pd
        #define vstore _mm256_storeu_pd
        #define vstore_nt _mm256_stream_pd

        #define vfma _mm256_fmadd_pd
        #define vadd(a,b) _mm256_add_pd(a,b)
        #define vset _mm256_set1_pd
        #define vsetzero _mm256_setzero_pd
        #define vhreduce(a)\
        a=_mm256_hadd_pd(a,a); \
        a=_mm256_hadd_pd(a,a);
        // #define vnop _mm256_blend_pd
        #define vnop _mm256_fmadd_pd

        #define lfence _mm_lfence
        #define mfence _mm_mfence
        #define rdtsc __rdtsc

        inline double hsum_double_avx(__m256d v) {
            __m128d vlow  = _mm256_castpd256_pd128(v);
            __m128d vhigh = _mm256_extractf128_pd(v, 1); // high 128
                    vlow  = _mm_add_pd(vlow, vhigh);     // reduce down to 128

            __m128d high64 = _mm_unpackhi_pd(vlow, vlow);
            return  _mm_cvtsd_f64(_mm_add_sd(vlow, high64));  // reduce to scalar
        }

    #else // not using an intel compiler try some hacks
        #include <x86intrin.h>
        #include <immintrin.h>

        // Instruction definition for manually vectorized code
        #define rtype __m256d
        #define vfma _mm256_fmadd_pd
        #define vload _mm256_loadu_pd
        #define vstore _mm256_storeu_pd
        #define vset _mm256_set1_pd

        #define lfence __builtin_ia32_lfence
        #define mfence __builtin_ia32_mfence
        #define rdtsc  __builtin_ia32_rdtsc
    #endif
#else
    // Not x86 (e.g. AArch64): the fences are no-ops and readTSC() reads the
    // architectural counter instead of the TSC.
    #define mfence()
    #define lfence()

    // The hand-vectorized J-Stream kernel is written against 4-wide double
    // AVX2 registers. A generic vector of the same width keeps it building
    // here; GCC and Clang lower it to pairs of NEON instructions.
    typedef double rtype __attribute__((vector_size(32)));

    inline rtype vload(const double *p) { rtype r; std::memcpy(&r, p, sizeof(r)); return r; }
    inline void vstore(double *p, rtype v) { std::memcpy(p, &v, sizeof(v)); }
    inline rtype vset(double x) { return (rtype){ x, x, x, x }; }
    inline rtype vfma(rtype a, rtype b, rtype c) { return a * b + c; }
#endif

// __assume_aligned is an Intel compiler builtin. GCC and Clang spell the
// same hint __builtin_assume_aligned.
#ifndef INTEL_COMPILER
    #define __assume_aligned(ptr, align) ((void) __builtin_assume_aligned((ptr), (align)))
#endif

// #define DEBUG
// #define DEBUG_BITSET
// #define DEBUG_STM
// #define DEBUG_RESIDUE
// #define DEBUG_SPARSE_MATRIX
// #define DEBUG_RESIDUE_COMBINATION

#define DEFAULT_CACHE_FLUSH_SIZE 1024 * 1024 * 8 // 4 Mi
#define CACHE_BLOCK_SIZE 64

extern ITYPE CACHE_NUM_WAYS;

#define PAGE_SIZE ((size_t)(4 * 1024))  // 4 KiB

#define DEFAULT_LLC 1024 * 1024
#define CREATE_MULTI_OUTPUT_THRESHOLD 10
#define ALIGNED_ACCESS 64

#define WORD_SIZE 8 // 8 bytes in a word

#define ALLOC_ALIGNMENT 64
#define WARMUP_DIVIDER 6

// #define PADDING_B 8
// #define PADDING_C 8

#define PADDING_B 0
#define PADDING_C 0

#define SPECIAL_THRESHOLD 128   // MAGIC NUMBER -- BECAUSE WHO DOESN'T LOVE SOME MAGIC
#define BIN_SEARCH_THRESHOLD 128

// #define LARGE_ARRAY      // uncomment this to allocate a single large array of layers * matrix size

// Tolerance of the correctness checks (check_simple in spmm/simple.h;
// are_equal / are_equal_multiset in Reader.h). An output fails when it is NaN
// or infinite, or when
//     |reference - result| > max( CHECK_ROUNDING_FACTOR * eps(T) * n * absacc,
//                                 CHECK_ABS_TOLERANCE )
// with n the number of terms summed and absacc the sum of their magnitudes
// (recorded by the reference): the worst-case rounding error of any summation
// order with a 4x margin. A correct kernel passes; one dropped non-zero fails.
#define CHECK_ROUNDING_FACTOR 4.0
#define CHECK_ABS_TOLERANCE 1e-9

// Fallback for are_equal / are_equal_multiset without magnitudes: a relative
// tolerance of CHECK_NOMAG_REL_EPS * eps(T).
#define CHECK_NOMAG_REL_EPS 1e5

// The dense operands (generate_dense, Reader.h) hold k / 2^DENSE_FILL_BITS in
// [-1, 1), exactly representable in float and double.
#define DENSE_FILL_BITS 23

// Pattern matrices get (rand() % SYNTHETIC_VALUE_RANGE) / SYNTHETIC_VALUE_RANGE
// per stored entry (Reader.h), the same values the ASpT baseline draws.
#define SYNTHETIC_VALUE_RANGE 1048576

// Cycles-to-seconds divisor: the frequency of the counter readTSC() reads,
// measured at startup (clock_frequency() in utils/util.h).
#define CLOCK_FREQUENCY (clock_frequency())

/////////////////////// System memory configuration ///////////////////////
const size_t MEMORY_CAPACITY = ((size_t)128 * (size_t)1024 * (size_t)1024 * (size_t)1024); // 128 GiB

extern double alpha_val;    // latency impact of the MAC operation
extern double beta_val;     // latency impact of the memory operation
extern bool global_debug;



/////////////////////// Runtime configurations for which methods to call ///////////////////////


// #define RUN_CHARACTERIZATION
#define RUN_RESIDUE_GENERATED_TILE_SIZE // Generate tile sizes using the residue matrix model

// #define RUN_PINTOOL_MEMORY_TRACING

#define RUN_ASPT_SPECIAL
// #define RUN_ASPT_SPECIAL_DENSE_OPT
#define RUN_ADAPTIVE_2D_TILING
// #define ASPT_SPECIAL_SIMD_PARALLEL


#define DATA_MOVEMENT_EXPERIMENT

// #define OMP_SCHEDULE static
#define OMP_SCHEDULE dynamic

enum runtype {
    RASSM = 0,
    JSTREAM,
    ASPT,
    CSR_32,
    CSF_US,
    CSF_UO,
    INTEL_MKL,
};

const std::map<std::string, runtype> str_to_runtype = {
    {"RASSM", runtype::RASSM},
    {"JSTREAM", runtype::JSTREAM},
    {"ASPT", runtype::ASPT},
    {"CSR_32", runtype::CSR_32},
    {"CSF_US", runtype::CSF_US},
    {"CSF_UO", runtype::CSF_UO},
    {"INTEL_MKL", runtype::INTEL_MKL}
};

const std::map<runtype, std::string> runtype_to_str = {
    {runtype::RASSM, "RASSM"},
    {runtype::JSTREAM, "JSTREAM"},
    {runtype::ASPT, "ASPT"},
    {runtype::CSR_32, "CSR_32"},
    {runtype::CSF_US, "CSF_US"},
    {runtype::CSF_UO, "CSF_UO"},
    {runtype::INTEL_MKL, "INTEL_MKL"}
};

#endif // CONFIG_H
