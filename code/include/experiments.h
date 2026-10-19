#ifndef EXPERIMENTS_H
#define EXPERIMENTS_H

#include "Reader.h"
#include "utils/Statistics.h"
#include "utils/util.h"
#include "config.h"
#include "global.h"


#include "matrices/ATM.h"
#include "matrices/CSR.h"
#include "matrices/CSF.h"
#include "matrices/DCSC.h"
#include "matrices/Matrix.h"

#ifdef INTEL_COMPILER
    #include "spmm/simple.h"
    #include "spmm/jstream.h"
    #include "spmm/kstream.h"
    #include "spmm/taco.h"

    #include "sddmm/tiled.h"
    #include "sddmm/simple.h"

    #include "mkl_spblas.h" // for Intel MKL
#else   // Might be using a compiler that does not recoganize Intel intrinsics
    #include "spmm/jstream.h"
    #include "spmm/kstream.h"
    #include "spmm/simple.h"
    #include "spmm/taco.h"

    #include "sddmm/simple.h"
    #include "sddmm/tiled.h"
#endif

#include <sched.h>


#define CACHE_FLUSH_EXPR


#ifdef CACHE_FLUSH_EXPR
    #define CACHE_FLUSH     {                                                                       \
                                cache_flush(num_threads);                                           \
                                lfence();                                                       \
                            }
#else
    #define CACHE_FLUSH // Nothing
#endif

// Run n warmup iterations
#define RUN_WARMUP
#define RUN_CORRECTNESS_CHECK

// Helper to reset matrices in parallel
template <typename T, typename ITYPE>
static void reset_matrix_helper(T *arr, size_t size)
{
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < size; i++) {
        arr[i] = ((T) 0);
    }
}

template<typename T, typename ITYPE>
static void reset_matrix_helper(T **arr, size_t size, ITYPE layers)
{
    for (ITYPE l = 0; l < layers; l++) {
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < size; i++) {
            arr[l][i] = ((T) 0);
        }
    }
}

#define MEM_RESET(arr, size, layers) reset_matrix_helper<T, ITYPE>(arr, size, layers)

// f - spmm function to call
// A - The sparse matrix pointer
// Ti - Row panel height
// Tk - Tk
#define RUN_TIMING(f, A, Ti, Tk)        {                                                                               \
                                            stats_t<long long, ITYPE> cycle_counts;                                     \
                                            cycle_counts.name = "Cycle Counts";                                         \
                                                                                                                        \
                                            for ( ITYPE i = 0; i < n; i++ ) {                                           \
                                                                                                                        \
                                                T *input = &(B[ (i % layers) ][0]);                                     \
                                                T *output = &(C[ (i % layers) ][0]);                                    \
                                                                                                                        \
                                                CACHE_FLUSH;                                                            \
                                                                                                                        \
                                                long long duration = f(*A, input, output, feature, Ti, Tk, chunk_size); \
                                                                                                                        \
                                                cycle_counts.insert(duration);                                          \
                                                                                                                        \
                                            }                                                                           \
                                            cycle_counts.process();                                                     \
                                            cycle_counts.print();                                                       \
                                            double median_time = (double) cycle_counts.median / CLOCK_FREQUENCY;        \
                                            std::cout << "Median Time: " << median_time << std::endl;                   \
                                            double flop_count = 2 * ((size_t) A->nnzs) * ((size_t) feature);            \
                                            double gflops = flop_count / median_time / 1E9;                             \
                                            std::cout << "GFLOPS: " << gflops << std::endl;                             \
                                        }



#define RUN_MKL_TIMING          {                                                                                   \
                                        stats_t<long long, ITYPE> cycle_counts;                                     \
                                        cycle_counts.name = "Cycle Counts";                                         \
                                                                                                                    \
                                        for ( ITYPE i = 0; i < n; i++ ) {                                           \
                                                                                                                    \
                                            T *input = &(B[ (i % layers) ][0]);                                     \
                                            T *output = &(C[ (i % layers) ][0]);                                    \
                                                                                                                    \
                                            CACHE_FLUSH;                                                            \
                                                                                                                    \
                                            auto start_cycle = readTSC();                                           \
                                            mkl_sparse_d_mm( SPARSE_OPERATION_NON_TRANSPOSE, mkl_alpha, mkl_S, mkl_S_desc, SPARSE_LAYOUT_ROW_MAJOR, input, mkl_feature, mkl_feature, mkl_beta, output, mkl_feature ); \
                                            auto end_cycle = readTSC();                                             \
                                                                                                                    \
                                            cycle_counts.insert( (end_cycle - start_cycle) );                       \
                                                                                                                    \
                                        }                                                                           \
                                        cycle_counts.process();                                                     \
                                        cycle_counts.print();                                                       \
                                        double median_time = (double) cycle_counts.median / CLOCK_FREQUENCY;        \
                                        std::cout << "Median Time: " << median_time << std::endl;                   \
                                        double flop_count = ((size_t) 2) * (((size_t) mkl_nnzs) * ((size_t)mkl_feature));                             \
                                        double gflops = flop_count / median_time / 1E9;                             \
                                        std::cout << "GFLOPS: " << gflops << std::endl;                             \
                                }


// f - spmm function to call
// A - The sparse matrix pointer
// Ti - Row panel height
// Tk - Tk
#define RUN_WARMUP_EXPR(f, A, Ti, Tk)   {                                                                               \
                                            stats_t<long long, ITYPE> cycle_counts("Cycle Counts");                     \
                                                                                                                        \
                                            for ( ITYPE i = 0; i < (n/WARMUP_DIVIDER); i++ ) {                          \
                                                                                                                        \
                                                T *input = &(B[ (i % layers) ][0]);                                     \
                                                T *output = &(C[ (i % layers) ][0]);                                    \
                                                                                                                        \
                                                CACHE_FLUSH;                                                            \
                                                                                                                        \
                                                long long duration = f(*A, input, output, feature, Ti, Tk, chunk_size); \
                                                                                                                        \
                                                cycle_counts.insert(duration);                                          \
                                                                                                                        \
                                            }                                                                           \
                                            cycle_counts.process();                                                     \
                                            cycle_counts.print();                                                       \
                                            double median_time = (double) cycle_counts.median / CLOCK_FREQUENCY;        \
                                            std::cout << "Warmup Median Time: " << median_time << std::endl;            \
                                                                                                                        \
                                        }




#ifdef RUN_CORRECTNESS_CHECK
#define RUN_CHECK(f, A, Ti, Tk) {                                                                                                           \
                                    size_t check_count = (size_t) nrows * (size_t) (feature + PADDING_C);                                    \
                                    T *check_O = (T *) alloc_aligned( check_count * sizeof(T) );                                            \
                                    T *O = (T *) alloc_aligned( check_count * sizeof(T) );                                                  \
                                                                                                                                            \
                                    reset_matrix_helper<T, ITYPE>( check_O, check_count );                                                  \
                                    reset_matrix_helper<T, ITYPE>( O, check_count );                                                        \
                                                                                                                                            \
                                    f<T, ITYPE>( *A, B[0], O, feature, Ti, Tk, chunk_size );                                                \
                                    auto check_result = check_simple<T, ITYPE>( *S_csr, B[0], check_O, feature, O );                        \
                                    std::cout << "Is correct? " << check_result << std::endl;                                               \
                                                                                                                                            \
                                    std::free(check_O);                                                                                     \
                                    std::free(O);                                                                                           \
                                }
#else
#define RUN_CHECK(f, A, Ti, Tk)
#endif

#define PRINT_TYPE(T) std::cout << "T: " << T << std::endl;

#define LARGE_ARRAY_SIZE ( 1024 * 1024 * 1024 / sizeof(double) )
#define ERROR_THRESHOLD 0.03    // We can tolerate a 3% error

template <typename T, typename ITYPE>
void data_movement_experiment( std::string mtx_filename, ITYPE feature, ITYPE Ti, ITYPE Tj, ITYPE Tk, ITYPE n, ITYPE num_threads = 1, ITYPE chunk_size = 1, ITYPE layers = 1, ITYPE num_panels = 0, ITYPE *num_panels_per_thread = nullptr, struct workitem *work_list = nullptr, ITYPE *panel_worklist = nullptr, ITYPE num_partitions = 2, std::vector<struct panel_t> *adaptive_panels = nullptr, ITYPE fixed_nnzs = 0, runtype run_mode = runtype::RASSM )
{
    ITYPE nrows, ncols, nnzs;
    std::pair<ITYPE, ITYPE> *locs = nullptr;
    T* vals = nullptr;
    bool using_global = true;

    CSR<T, ITYPE> *S_csr = nullptr;
    DCSC<T, ITYPE> *S_dcsc = nullptr;
    CSF<T, ITYPE> *S_csf = nullptr;
    ATM<T, ITYPE> *S_atm = nullptr;

    if (global_locs && global_vals) {
        locs = global_locs;
        vals = global_vals;
        nrows = global_nrows;
        ncols = global_ncols;
        nnzs = global_nnzs;
    } else {
        using_global = false;
        read_mtx_matrix_into_arrays(mtx_filename.c_str(), &locs, &vals, &nrows, &ncols, &nnzs);
        assert( locs && vals && (nnzs > 0) && (ncols > 0) && (nnzs > 0) && "Could not read mtx file" );
    }

    S_csr = new CSR<T, ITYPE>( nrows, ncols, nnzs, locs, vals );

    std::cout << "M: " << S_csr->nrows << std::endl;
    std::cout << "N: " << S_csr->ncols << std::endl;
    std::cout << "NNZ: " << S_csr->nnzs << std::endl;

    if (chunk_size == -1) {
        ITYPE num_panels = CEIL(S_csr->nrows, Ti);
        chunk_size = CEIL(num_panels, num_threads);
    }
    print_status("Chunk size for openmp: %d\n", chunk_size);
    // std::cout << "Chunk Size: " << chunk_size << std::endl;

    if (run_mode == runtype::JSTREAM) {
        S_dcsc = new DCSC<T, ITYPE>( nrows, ncols, nnzs, locs, vals, Ti );
        print_status("Matrix structure verified?: %d\n", verify_matrices( *S_csr, *S_dcsc ));
    } else if (run_mode == runtype::CSR_32) {

    } else if (run_mode == runtype::CSF_US || run_mode == runtype::CSF_UO) {
        // First generate the tiled CSF coordinate ordering, then call the constructor
        ITYPE *C1 = nullptr, *C2 = nullptr, *C3 = nullptr, *C4 = nullptr;

        ITYPE num_csf_fibers = 0;
        if ( (*adaptive_panels).size() > 0 ) {
            print_status("[CSF] Building rassm csf matrix\n");
            num_csf_fibers = generate_coo_representation_rassm(nnzs, locs, vals, *adaptive_panels, &C1, &C2, &C3, &C4);
        } else {
            if (fixed_nnzs > 0) {
                print_status("[CSF] Building fixed nnzs csf matrix\n");
                num_csf_fibers = generate_fixed_nnzs_coo_representation(nnzs, locs, vals, fixed_nnzs, &C1, &C2, &C3, &C4);
            } else {
                print_status("[CSF] Building fixed size csf matrix\n");
                num_csf_fibers = generate_coo_representation(Ti, Tj, nnzs, locs, vals, &C1, &C2, &C3, &C4);
            }
        }
        std::cout << "Unique Fibers: " << num_csf_fibers << std::endl;

        S_csf = new CSF<T, ITYPE>( nrows, ncols, nnzs, num_csf_fibers, C1, C2, C3, C4, vals );

        bool csf_correct = verify_matrix_structure( *S_csr, *S_csf );
        std::cout << "CSF Matrix correct? " << csf_correct << std::endl;

        if (C1) { std::free(C1); }
        if (C2) { std::free(C2); }
        if (C3) { std::free(C3); }
        if (C4) { std::free(C4); }

    } else if (run_mode == runtype::RASSM) {
        S_atm = new ATM<T, ITYPE>( nrows, ncols, nnzs, locs, vals, *adaptive_panels );
        auto atm_correct = verify_matrix_structure( *S_csr, *S_atm );
        std::cout << "ATM Matrix correct? " << atm_correct << std::endl;
    } else {

    }

    size_t sizeB = (size_t) ncols * (size_t) (feature + PADDING_B) * sizeof(T);
    size_t sizeB_rounded = CEIL(sizeB, PAGE_SIZE) * PAGE_SIZE;
    size_t countB = CEIL(sizeB_rounded, sizeof(T));

    size_t sizeC = (size_t) nrows * (size_t) (feature + PADDING_C) * sizeof(T);
    size_t sizeC_rounded = CEIL(sizeC, PAGE_SIZE) * PAGE_SIZE;
    size_t countC = CEIL(sizeC_rounded, sizeof(T));

    T *B[layers];
    T *C[layers];

    for ( ITYPE l = 0; l < layers; l++ ) {
        B[l] = generate_dense<T, ITYPE>( countB );
        C[l] = generate_zeroes<T, ITYPE>( countC );
    }

    if (run_mode == runtype::CSR_32) {
        PRINT_TYPE("CSR_ROW_PANEL_COMPILER");

        RUN_CHECK(csr_row_panel_compiler_vectorized, S_csr, Ti, Tk);

        RUN_WARMUP_EXPR(csr_row_panel_compiler_vectorized, S_csr, Ti, Tk);

        MEM_RESET(C, countC, layers);

        RUN_TIMING(csr_row_panel_compiler_vectorized, S_csr, Ti, Tk);
    } else if (run_mode == runtype::JSTREAM) {
        PRINT_TYPE("DCSC_JSTREAM");

        RUN_CHECK(spmm_dcsc_jstream, S_dcsc, Ti, Tk);

        RUN_WARMUP_EXPR(spmm_dcsc_jstream, S_dcsc, Ti, Tk);

        MEM_RESET(C, countC, layers);

        RUN_TIMING(spmm_dcsc_jstream, S_dcsc, Ti, Tk);
    } else if (run_mode == runtype::CSF_US || run_mode == runtype::CSF_UO) {
        PRINT_TYPE("CSF_KSTREAM");

        RUN_CHECK(spmm_csf_compiler_vectorized, S_csf, Ti, Tj);

        RUN_WARMUP_EXPR(spmm_csf_compiler_vectorized, S_csf, Ti, Tj);

        MEM_RESET(C, countC, layers);

        RUN_TIMING(spmm_csf_compiler_vectorized, S_csf, Ti, Tj);
    } else if (run_mode == runtype::RASSM) {
        PRINT_TYPE("CSR_ATM_KSTREAM");
        Tj = Tk;

        RUN_CHECK(spmm_atm_kstream_compiler_vectorized, S_atm, Ti, Tj);

        RUN_WARMUP_EXPR(spmm_atm_kstream_compiler_vectorized, S_atm, Ti, Tj);

        MEM_RESET(C, countC, layers);

        RUN_TIMING(spmm_atm_kstream_compiler_vectorized, S_atm, Ti, Tj);
    } else if (run_mode == runtype::INTEL_MKL) {
#ifndef INTEL_COMPILER
        // mkl_spblas.h is only included in the Intel compiler build above.
        print_error_exit("[Experiment]: INTEL_MKL needs a build with the Intel compiler and MKL\n");
#else
        PRINT_TYPE("INTEL MKL SPMM");

        sparse_matrix_t mkl_S;
        struct matrix_descr mkl_S_desc;
        mkl_S_desc.type = SPARSE_MATRIX_TYPE_GENERAL;
        T mkl_alpha = 1.0;
        T mkl_beta =  0.0;

        MKL_INT mkl_n = n;
        MKL_INT mkl_nrows = S_csr->nrows;
        MKL_INT mkl_ncols = S_csr->ncols;
        MKL_INT mkl_feature = feature;
        MKL_INT mkl_nnzs = S_csr->nnzs;
        MKL_INT *mkl_row_start = (MKL_INT *) alloc_aligned(sizeof(MKL_INT) * mkl_nrows);
        MKL_INT *mkl_row_end = (MKL_INT *) alloc_aligned(sizeof(MKL_INT) * mkl_nrows);
        MKL_INT *mkl_cols = (MKL_INT *) alloc_aligned(sizeof(MKL_INT) * mkl_nnzs);

        for ( ITYPE i = 0; i < mkl_nrows; i++ ) {
            mkl_row_start[i] = S_csr->row_ptr[i];
            mkl_row_end[i] = S_csr->row_ptr[i + 1];
        }

        for ( ITYPE i = 0; i < mkl_nnzs; i++ ) {
            mkl_cols[i] = S_csr->cols[i];
        }

        // create the MKL csr matrix
        sparse_status_t status = mkl_sparse_d_create_csr( &mkl_S, SPARSE_INDEX_BASE_ZERO, mkl_nrows, mkl_ncols, mkl_row_start, mkl_row_end, mkl_cols, S_csr->vals );
        if ( status != SPARSE_STATUS_SUCCESS ) {
            print_error_exit("Could not create mkl sparse matrix");
        }

        auto hint_start_time = std::chrono::high_resolution_clock::now();
        status = mkl_sparse_set_mm_hint( mkl_S, SPARSE_OPERATION_NON_TRANSPOSE, mkl_S_desc, SPARSE_LAYOUT_ROW_MAJOR, mkl_feature, mkl_n );
        auto hint_end_time = std::chrono::high_resolution_clock::now();
        std::cerr << "MKL hint execution time: " << std::chrono::duration<double>( hint_end_time - hint_start_time ).count() << std::endl;

        #ifdef RUN_WARMUP
        {
            stats_t<long long, ITYPE> cycle_counts;
            cycle_counts.name = "Cycle Counts";
            for ( ITYPE i = 0; i < n/WARMUP_DIVIDER; i++ ) {
                T *input = &(B[ (i % layers) ][0]);
                T *output = &(C[ (i % layers) ][0]);
                CACHE_FLUSH;

                // Need to do the timing here
                auto start_cycle = readTSC();
                mkl_sparse_d_mm( SPARSE_OPERATION_NON_TRANSPOSE, mkl_alpha, mkl_S, mkl_S_desc, SPARSE_LAYOUT_ROW_MAJOR, input, mkl_feature, mkl_feature, mkl_beta, output, mkl_feature );
                auto end_cycle = readTSC();
                long long duration = end_cycle - start_cycle;
                cycle_counts.insert(duration);
            }
            cycle_counts.process();
            cycle_counts.print();
            double median_time = (double) cycle_counts.median / CLOCK_FREQUENCY;
            std::cout << "Warmup Median Time: " << median_time << std::endl;
            double flop_count = 2 * mkl_nnzs * feature;
            double gflops = flop_count / median_time / 1E9;
        }
        #endif
        MEM_RESET(C, countC, layers);

        RUN_MKL_TIMING;
#endif // INTEL_COMPILER

    } else {
        print_error_exit("[Experiment]: Unknown run-mode\n");
    }

    // Free all allocated memory
    for (ITYPE l = 0; l < layers; l++) {
        release_memory(B[l]);
        release_memory(C[l]);
    }

    if (S_dcsc) { delete S_dcsc; }
    if (S_csr) { delete S_csr; }
    if (S_csf) { delete S_csf; }
    if (S_atm) { delete S_atm; }

    if (!using_global) {
        if (locs) { delete[] locs; }
        if (vals) { delete[] vals; }
    }

    return;
}


#define RUN_SDDMM_KERNEL_WARMUP(f, s, o)                                                                \
                                {                                                                       \
                                    stats_t<long long, ITYPE> cycle_counts;                             \
                                    cycle_counts.name = "Cycle Count";                                  \
                                    for ( ITYPE i = 0; i < (n/10); i++ ) {                              \
                                        T *d1 = &B[ (i % layers) ][0];                                  \
                                        T *d2 = &C[ (i % layers) ][0];                                  \
                                        T *output = &o[ (i % layers) ][0];                              \
                                        CACHE_FLUSH;                                                    \
                                        long long duration = f( *s, d1, d2, output, feature, Ti, Tk, chunk_size );  \
                                        cycle_counts.insert( duration );                                \
                                    }                                                                   \
                                    cycle_counts.process();                                             \
                                    cycle_counts.print();                                               \
                                    double median_time = (double) cycle_counts.median / CLOCK_FREQUENCY;\
                                    std::cout << "Warmup Median Time: " << median_time << std::endl;    \
                                }


#ifdef TRACK_PARALLEL_STATS

// p - perf object
// s - stats object
// e - stats type
#define RUN_SDDMM_KERNEL(f, sp, o, p, s, e)                                                             \
                                {                                                                       \
                                    stats_t<long long, ITYPE> cycle_counts;                             \
                                    cycle_counts.name = "Cycle Count";                                  \
                                    for ( ITYPE i = 0; i < n; i++ ) {                                   \
                                        T *d1 = &B[ (i % layers) ][0];                                  \
                                        T *d2 = &C[ (i % layers) ][0];                                  \
                                        T *output = &o[ (i % layers) ][0];                              \
                                        CACHE_FLUSH;                                                    \
                                        PERF_START(p);                                                  \
                                        long long duration = f( *sp, d1, d2, output, feature, Ti, Tk, chunk_size );  \
                                        PERF_STOP(p, s);                                                \
                                        cycle_counts.insert( duration );                                \
                                    }                                                                   \
                                    cycle_counts.process();                                             \
                                    cycle_counts.print();                                               \
                                    double median_time = (double) cycle_counts.median / CLOCK_FREQUENCY;\
                                    std::cout << "Median Time: " << median_time << std::endl;           \
                                    ITYPE num_events_to_print = perf::NUM_EVENTS_PER_SET;               \
                                    if (e == perf_event_set::CACHE_STALL_EVENTS) {                      \
                                        num_events_to_print = NUM_CACHE_STALL_EVENTS;                   \
                                    } else if (e == perf_event_set::NAMED_CACHE_EVENTS) {               \
                                        num_events_to_print = NUM_NAMED_CACHE_EVENTS;                   \
                                    } else if (e == perf_event_set::L3_CACHE_EVENTS) {                  \
                                        num_events_to_print = NUM_L3_CACHE_EVENTS;                      \
                                    } else if (e == perf_event_set::NAMED_STALL_EVENTS) {               \
                                        num_events_to_print = NUM_NAMED_STALL_EVENTS;                   \
                                    }                                                                   \
                                    auto ret_stats = PERF_PRINT(e, s, num_threads, num_events_to_print);    \
                                    if ( e == perf_event_set::NAMED_STALL_EVENTS ) {                    \
                                        for ( ITYPE counter = 0; counter < NUM_NAMED_STALL_EVENTS; counter++ ) {    \
                                            double frac_stalled = ((double) CEIL( ret_stats[counter].median, num_threads )) / ((double) cycle_counts.median); \
                                            double perc_stalled = frac_stalled * 100.0;                 \
                                            std::cout << "Fraction -- " << ret_stats[counter].name << " -- " << frac_stalled << std::endl; \
                                            std::cout << "Percentage Stalled -- " << perc_stalled << std::endl; \
                                        }                                                               \
                                    }                                                                   \
                                    size_t flop_count = ((size_t)feature) * 2 * ((size_t)sp->nnzs) + ((size_t) sp->nnzs); \
                                    std::cout << "FLOP COUNT: " << flop_count << std::endl;             \
                                    double gflops = ((double)flop_count) / median_time / 1E9;           \
                                    std::cout << "GFLOPS: " << gflops << std::endl;                     \
                                }

#else

#define RUN_SDDMM_KERNEL(f, s, o)                                                                       \
                                {                                                                       \
                                    stats_t<long long, ITYPE> cycle_counts;                             \
                                    cycle_counts.name = "Cycle Count";                                  \
                                    for ( ITYPE i = 0; i < n; i++ ) {                                   \
                                        T *d1 = &B[ (i % layers) ][0];                                  \
                                        T *d2 = &C[ (i % layers) ][0];                                  \
                                        T *output = &o[ (i % layers) ][0];                              \
                                        CACHE_FLUSH;                                                    \
                                        long long duration = f( *s, d1, d2, output, feature, Ti, Tk, chunk_size );  \
                                        cycle_counts.insert( duration );                                \
                                    }                                                                   \
                                    cycle_counts.process();                                             \
                                    cycle_counts.print();                                               \
                                    double median_time = (double) cycle_counts.median / CLOCK_FREQUENCY;\
                                    std::cout << "Median Time: " << median_time << std::endl;           \
                                    size_t flop_count = ((size_t)feature) * 2 * ((size_t)s->nnzs) + ((size_t) s->nnzs); \
                                    double gflops = ((double)flop_count) / median_time / 1E9;           \
                                    std::cout << "GFLOPS: " << gflops << std::endl;                     \
                                }

#endif // TRACK_PARALLEL_STATS

// SDDMM check against sddmm_simple. CSR and ATM write the output in CSR
// non-zero order and are compared element by element; CSF writes it in its
// own value order and DCSC in column-major order, so those are compared as
// sorted lists (are_equal_multiset). Each element's rounding bound comes from
// the reference's magnitudes over K + 1 rounding steps.
#define SDDMM_CORRECTNESS_CHECK_WITH(f, S, cmp)                                                         \
                                {                                                                       \
                                    T *O_correct = generate_zeroes<T, ITYPE>( countO );                 \
                                    T *O_check = generate_zeroes<T, ITYPE>( countO );                   \
                                    std::vector<double> absacc( countO, 0.0 );                          \
                                                                                                        \
                                    sddmm_simple( *S_csr, &B[0][0], &C[0][0], O_correct, feature, absacc.data() ); \
                                    f( *S, &B[0][0], &C[0][0], O_check, feature, Ti, Tk, chunk_size );  \
                                                                                                        \
                                    auto correct = (cmp);                                               \
                                    std::cout << "Is correct? " << (correct==0) << std::endl;           \
                                    std::free(O_correct);                                               \
                                    std::free(O_check);                                                 \
                                }

#ifdef RUN_CORRECTNESS_CHECK
#define RUN_SDDMM_CHECK(f, S)           SDDMM_CORRECTNESS_CHECK_WITH(f, S, are_equal( O_correct, O_check, (ITYPE) nnzs, absacc.data(), feature + 1.0 ))
#define RUN_SDDMM_CHECK_UNORDERED(f, S) SDDMM_CORRECTNESS_CHECK_WITH(f, S, are_equal_multiset( O_correct, O_check, (ITYPE) nnzs, absacc.data(), feature + 1.0 ))
#else
#define RUN_SDDMM_CHECK(f, S)
#define RUN_SDDMM_CHECK_UNORDERED(f, S)
#endif


template <typename T, typename ITYPE>
void data_movement_experiment_sddmm( std::string mtx_filename, ITYPE feature, ITYPE Ti, ITYPE Tj, ITYPE Tk, ITYPE n, ITYPE num_threads = 1, ITYPE chunk_size = 1, ITYPE layers = 1, ITYPE num_panels = 0, ITYPE *num_panels_per_thread = nullptr, struct workitem *work_list = nullptr, ITYPE *panel_worklist = nullptr, ITYPE num_partitions = 2, std::vector<struct panel_t> *adaptive_panels = nullptr, ITYPE fixed_nnzs = 0, runtype run_mode = runtype::RASSM )
{
    // create sparse array
    ITYPE nrows, ncols, nnzs;
    std::pair<ITYPE, ITYPE> *locs = nullptr;
    T* vals = nullptr;
    bool using_global = false;

    CSR<T, ITYPE> *S_csr = nullptr;
    DCSC<T, ITYPE> *S_dcsc = nullptr;
    ATM<T, ITYPE> *S_atm = nullptr;
    CSF<T, ITYPE> *S_csf = nullptr;

    if ( global_locs && global_vals ) {
        locs = global_locs;
        vals = global_vals;
        nrows = global_nrows;
        ncols = global_ncols;
        nnzs = global_nnzs;
        using_global = true;
    } else {
        read_mtx_matrix_into_arrays(mtx_filename.c_str(), &locs, &vals, &nrows, &ncols, &nnzs);
        assert( locs && vals && (nnzs > 0) && (ncols > 0) && (nnzs > 0) && "Could not read mtx file" );
    }

    S_csr = new CSR<T, ITYPE>( nrows, ncols, nnzs, locs, vals );

    std::cout << "M: " << S_csr->nrows << std::endl;
    std::cout << "N: " << S_csr->ncols << std::endl;
    std::cout << "NNZ: " << S_csr->nnzs << std::endl;

    if (chunk_size == -1) {
        ITYPE num_panels = CEIL(S_csr->nrows, Ti);
        chunk_size = CEIL(num_panels, num_threads);
    }
    std::cout << "Chunk Size: " << chunk_size << std::endl;

    if (run_mode == runtype::JSTREAM) {
        S_dcsc = new DCSC<T, ITYPE>( nrows, ncols, nnzs, locs, vals, Ti );
        print_status("Matrix structure verified?: %d\n", verify_matrices( *S_csr, *S_dcsc ));
    } else if (run_mode == runtype::CSR_32) {

    } else if (run_mode == runtype::CSF_US || run_mode == runtype::CSF_UO) {
        // First generate the tiled CSF coordinate ordering, then call the constructor
        ITYPE *C1 = nullptr, *C2 = nullptr, *C3 = nullptr, *C4 = nullptr;
        ITYPE num_csf_fibers = 0;

        if ( (*adaptive_panels).size() > 0 ) {
            print_status("[CSF] Building rassm csf matrix\n");
            num_csf_fibers = generate_coo_representation_rassm(nnzs, locs, vals, *adaptive_panels, &C1, &C2, &C3, &C4);
        } else {
            if (fixed_nnzs > 0) {
                print_status("[CSF] Building fixed nnzs csf matrix\n");
                num_csf_fibers = generate_fixed_nnzs_coo_representation(nnzs, locs, vals, fixed_nnzs, &C1, &C2, &C3, &C4);
            } else {
                print_status("[CSF] Building fixed size csf matrix\n");
                num_csf_fibers = generate_coo_representation(Ti, Tj, nnzs, locs, vals, &C1, &C2, &C3, &C4);
            }
        }
        std::cout << "Unique Fibers: " << num_csf_fibers << std::endl;

        S_csf = new CSF<T, ITYPE>( nrows, ncols, nnzs, num_csf_fibers, C1, C2, C3, C4, vals );

        bool csf_correct = verify_matrix_structure( *S_csr, *S_csf );
        std::cout << "CSF Matrix correct? " << csf_correct << std::endl;

        if (C1) { std::free(C1); }
        if (C2) { std::free(C2); }
        if (C3) { std::free(C3); }
        if (C4) { std::free(C4); }

    } else if (run_mode == runtype::RASSM) {
        S_atm = new ATM<T, ITYPE>( nrows, ncols, nnzs, locs, vals, *adaptive_panels );
        bool atm_correct = verify_matrix_structure( *S_csr, *S_atm );
        std::cout << "ATM Matrix correct? " << atm_correct << std::endl;
    } else if (run_mode == runtype::INTEL_MKL) {
        // MKL has no SDDMM routine; the paper compares MKL for SpMM only.
        print_error_exit("[Experiment]: INTEL_MKL does not provide an SDDMM kernel\n");
    } else {
        print_error_exit("[Experiment]: Unknown run-mode\n");
    }

    // input dense arrays
    size_t sizeB = (size_t) ncols * (size_t) (feature + PADDING_B) * sizeof(T);
    size_t sizeB_rounded = CEIL(sizeB, PAGE_SIZE) * PAGE_SIZE;
    size_t countB = CEIL(sizeB_rounded, sizeof(T));

    size_t sizeC = (size_t) nrows * (size_t) (feature + PADDING_C) * sizeof(T);
    size_t sizeC_rounded = CEIL(sizeC, PAGE_SIZE) * PAGE_SIZE;
    size_t countC = CEIL(sizeC_rounded, sizeof(T));

    size_t sizeO = (size_t) nnzs * sizeof(T);
    size_t sizeO_rounded = CEIL(sizeO, PAGE_SIZE) * PAGE_SIZE;
    size_t countO = CEIL(sizeO_rounded, sizeof(T));

    #ifdef LARGE_ARRAY
        size_t countC_alloc = countC * (size_t) layers;
        size_t countB_alloc = countB * (size_t) layers;

        T *B = generate_dense<T, ITYPE>( countB_alloc );
        T *C = generate_zeroes<T, ITYPE>( countC_alloc );
    #else
        T *B[layers];
        T *C[layers];
        T *O[layers];

        for ( ITYPE l = 0; l < layers; l++ ) {
            B[l] = generate_dense<T, ITYPE>( countB );
            C[l] = generate_dense<T, ITYPE>( countC );
            O[l] = generate_zeroes<T, ITYPE>( countO );
        }
    #endif

    if (run_mode == runtype::CSR_32) {
        PRINT_TYPE("SDDMM_CSR_ROW_PANEL_COMPILER");

        RUN_SDDMM_CHECK(sddmm_csr_row_panel_compiler_vectorized, S_csr);

        RUN_SDDMM_KERNEL_WARMUP(sddmm_csr_row_panel_compiler_vectorized, S_csr, O);

        MEM_RESET(O, countO, layers);

        RUN_SDDMM_KERNEL(sddmm_csr_row_panel_compiler_vectorized, S_csr, O);
    } else if (run_mode == runtype::JSTREAM) {
        PRINT_TYPE("SDDMM_DCSC_JSTREAM");

        RUN_SDDMM_CHECK_UNORDERED(sddmm_jstream, S_dcsc);

        RUN_SDDMM_KERNEL_WARMUP(sddmm_jstream, S_dcsc, O);

        MEM_RESET(O, countO, layers);

        RUN_SDDMM_KERNEL(sddmm_jstream, S_dcsc, O);
    } else if (run_mode == runtype::CSF_US || run_mode == runtype::CSF_UO) {
        PRINT_TYPE("SDDMM_CSF");

        RUN_SDDMM_CHECK_UNORDERED(sddmm_csf, S_csf);

        RUN_SDDMM_KERNEL_WARMUP(sddmm_csf, S_csf, O);

        MEM_RESET(O, countO, layers);

        RUN_SDDMM_KERNEL(sddmm_csf, S_csf, O);
    } else if (run_mode == runtype::RASSM) {
        PRINT_TYPE("SDDMM_CSR_ATM_KSTREAM");
        Tj = Tk;

        RUN_SDDMM_CHECK(sddmm_kstream, S_atm);

        RUN_SDDMM_KERNEL_WARMUP(sddmm_kstream, S_atm, O);

        MEM_RESET(O, countO, layers);

        RUN_SDDMM_KERNEL(sddmm_kstream, S_atm, O);
    }

    #ifdef LARGE_ARRAY
        release_memory(B);
        release_memory(C);
    #else
        for (ITYPE l = 0; l < layers; l++) {
            release_memory(B[l]);
            release_memory(C[l]);
            release_memory(O[l]);
        }
    #endif


    if (!using_global) {
        if (locs) { delete[] locs; }
        if (vals) { delete[] vals; }
    }
    if (S_csr) { delete S_csr; }
    if (S_dcsc) { delete S_dcsc; }
    if (S_csf) { delete S_csf; }
    if (S_atm) { delete S_atm; }

}

#endif // EXPERIMENTS_H

