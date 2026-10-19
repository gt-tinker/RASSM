// kernel_check: every SpMM and SDDMM kernel against the reference on small
// matrices.
//
// For each matrix (synthetic ones, including a 300-row matrix that one panel
// covers and one with long rows that take the ATM's long-row path, plus
// data/test/FA.mtx when its path is given) and each K, it builds the formats
// the experiments build and checks:
//   - the ATM against the CSR (verify_matrix_structure) and its tiling
//     (verify_atm_tiling: CSR order kept, tiles in ascending column ranges);
//   - SpMM: RASSM (ATM), CSR_32, CSF_US, CSF_UO and JSTREAM with
//     check_simple;
//   - SDDMM: RASSM, CSR_32, CSF and JSTREAM with are_equal or
//     are_equal_multiset.
// The tiler runs with run-rassm.sh's configuration. Exit status 0 when every
// check passes. `-v` shows the status output.
#include "tiler_common.h"

#include "Reader.h"
#include "model.h"
#include "sddmm/simple.h"
#include "sddmm/tiled.h"
#include "spmm/jstream.h"
#include "spmm/kstream.h"
#include "spmm/simple.h"
#include "spmm/taco.h"

#include <cstdio>
#include <string>
#include <vector>

using namespace tiler_test;

static int failures = 0;

static void expect(bool ok, const std::string &what)
{
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if ( !ok ) { failures++; }
}

template <typename F>
static bool spmm_ok(CSR<T, ITYPE> &csr, T *B, ITYPE K, F &&kernel)
{
    size_t count = (size_t) csr.nrows * (size_t) K;
    T *ref = generate_zeroes<T, ITYPE>(count);
    T *out = generate_zeroes<T, ITYPE>(count);
    kernel(out);
    bool ok = check_simple<T, ITYPE>(csr, B, ref, K, out);
    std::free(ref);
    std::free(out);
    return ok;
}

template <typename F>
static bool sddmm_ok(CSR<T, ITYPE> &csr, T *B, T *C, ITYPE K, bool ordered, F &&kernel)
{
    size_t count = (size_t) csr.nnzs;
    T *ref = generate_zeroes<T, ITYPE>(count);
    T *out = generate_zeroes<T, ITYPE>(count);
    std::vector<double> absacc(count, 0.0);
    sddmm_simple(csr, B, C, ref, K, absacc.data());
    kernel(out);
    ITYPE bad = ordered ? are_equal(ref, out, csr.nnzs, absacc.data(), K + 1.0)
                        : are_equal_multiset(ref, out, csr.nnzs, absacc.data(), K + 1.0);
    std::free(ref);
    std::free(out);
    return bad == 0;
}

static void run_matrix(const Mat &M, ITYPE K)
{
    const std::string tag = M.name + " " + std::to_string(M.n) + "x" + std::to_string(M.m) + " K=" + std::to_string(K);
    ITYPE nnz = (ITYPE) M.e.size();
    std::vector<std::pair<ITYPE, ITYPE>> locs(M.e.begin(), M.e.end());
    std::vector<T> vals(M.v.begin(), M.v.end());
    CSR<T, ITYPE> csr(M.n, M.m, nnz, locs.data(), vals.data());

    T *B = generate_dense<T, ITYPE>((size_t) M.m * (size_t) K);  // input (SDDMM: D1)
    T *C = generate_dense<T, ITYPE>((size_t) M.n * (size_t) K);  // SDDMM: D2
    const ITYPE chunk = 1;

    // RASSM: the paper's tiling and the ATM built from it
    Config cfg; cfg.feature = K;
    std::vector<panel_t> panels = run_tiler(M, cfg);
    {
        std::vector<std::pair<ITYPE, ITYPE>> l2(M.e.begin(), M.e.end());
        std::vector<T> v2(M.v.begin(), M.v.end());
        ATM<T, ITYPE> atm(M.n, M.m, nnz, l2.data(), v2.data(), panels);
        expect(verify_matrix_structure(csr, atm), tag + " ATM holds the CSR's non-zeros");
        expect(verify_atm_tiling(csr, atm), tag + " ATM tiling keeps CSR order");
        expect(spmm_ok(csr, B, K, [&](T *O) { spmm_atm_kstream_compiler_vectorized<T, ITYPE>(atm, B, O, K, 0, 0, chunk); }),
               tag + " SpMM RASSM" + (atm.run_special ? " (long rows)" : ""));
        expect(sddmm_ok(csr, B, C, K, true, [&](T *O) { sddmm_kstream<T, ITYPE>(atm, B, C, O, K, 0, 0, chunk); }),
               tag + " SDDMM RASSM");
    }

    // CSR_32
    expect(spmm_ok(csr, B, K, [&](T *O) { csr_row_panel_compiler_vectorized<T, ITYPE>(csr, B, O, K, 32, K, chunk); }),
           tag + " SpMM CSR_32");
    expect(sddmm_ok(csr, B, C, K, true, [&](T *O) { sddmm_csr_row_panel_compiler_vectorized<T, ITYPE>(csr, B, C, O, K, 32, K, chunk); }),
           tag + " SDDMM CSR_32");

    // CSF_US (128 x 128 tiles) and CSF_UO (128 non-zeros per tile), as run-csf-*.sh
    for ( int uo = 0; uo < 2; uo++ ) {
        std::vector<std::pair<ITYPE, ITYPE>> l2(M.e.begin(), M.e.end());
        std::vector<T> v2(M.v.begin(), M.v.end());
        ITYPE *C1 = nullptr, *C2 = nullptr, *C3 = nullptr, *C4 = nullptr;
        ITYPE fibers = uo ? generate_fixed_nnzs_coo_representation(nnz, l2.data(), v2.data(), (ITYPE) 128, &C1, &C2, &C3, &C4)
                          : generate_coo_representation((ITYPE) 128, (ITYPE) 128, nnz, l2.data(), v2.data(), &C1, &C2, &C3, &C4);
        CSF<T, ITYPE> csf(M.n, M.m, nnz, fibers, C1, C2, C3, C4, v2.data());
        std::free(C1); std::free(C2); std::free(C3); std::free(C4);
        const std::string name = uo ? "CSF_UO" : "CSF_US";
        expect(verify_matrix_structure(csr, csf), tag + " " + name + " holds the CSR's non-zeros");
        expect(spmm_ok(csr, B, K, [&](T *O) { spmm_csf_compiler_vectorized<T, ITYPE>(csf, B, O, K, 128, 128, chunk); }),
               tag + " SpMM " + name);
        expect(sddmm_ok(csr, B, C, K, false, [&](T *O) { sddmm_csf<T, ITYPE>(csf, B, C, O, K, 128, 128, chunk); }),
               tag + " SDDMM " + name);
    }

    // JSTREAM: the model's tile choice, as main() makes it
    {
        std::vector<v_struct> temp(nnz);
        for ( ITYPE i = 0; i < nnz; i++ ) {
            temp[i].row = M.e[i].first; temp[i].col = M.e[i].second; temp[i].val = M.v[i]; temp[i].grp = 0;
        }
        std::qsort(temp.data(), nnz, sizeof(struct v_struct), compare2);
        init_model(M.n, M.m, nnz, temp.data());
        ITYPE Ti = 128, Tk = 512;
        pick_tile(Ti, Tk, K, (int) (cfg.cache / sizeof(double)), M.n, M.m, nnz);
        Ti = MIN(Ti, CEIL(M.n, (ITYPE) 4));
        Tk = MIN(K, Tk);
        std::vector<std::pair<ITYPE, ITYPE>> l2(M.e.begin(), M.e.end());
        std::vector<T> v2(M.v.begin(), M.v.end());
        DCSC<T, ITYPE> dcsc(M.n, M.m, nnz, l2.data(), v2.data(), Ti);
        expect(verify_matrices(csr, dcsc), tag + " DCSC holds the CSR's non-zeros");
        if ( K % 32 == 0 ) {
            expect(spmm_ok(csr, B, K, [&](T *O) { spmm_dcsc_jstream<T, ITYPE>(dcsc, B, O, K, Ti, Tk, chunk); }),
                   tag + " SpMM JSTREAM (Ti " + std::to_string(Ti) + ", Tk " + std::to_string(Tk) + ")");
        }
        expect(sddmm_ok(csr, B, C, K, false, [&](T *O) { sddmm_jstream<T, ITYPE>(dcsc, B, C, O, K, Ti, Tk, chunk); }),
               tag + " SDDMM JSTREAM");
    }

    std::free(B);
    std::free(C);
}

int main(int argc, char **argv)
{
    std::string fa_path;
    for ( int i = 1; i < argc; i++ ) {
        std::string a = argv[i];
        if ( a != "-v" ) { fa_path = a; }
    }
    quiet_stderr(argc, argv);
    omp_set_num_threads(4);

    std::vector<Mat> mats;
    mats.push_back(gen("unif", 300, 300, 3));       // one panel covers the matrix
    mats.push_back(gen("unif", 20000, 15000, 5));
    mats.push_back(gen("hub", 12000, 12000, 7));    // long rows
    mats.push_back(gen("plaw", 9000, 13000, 9));
    mats.push_back(gen("band", 10000, 10000, 1));
    mats.push_back(gen("gaps", 10000, 10000, 2));   // empty row blocks
    if ( !fa_path.empty() ) {
        std::pair<ITYPE, ITYPE> *locs = nullptr;
        T *vals = nullptr;
        ITYPE nr, nc, nz;
        read_mtx_matrix_into_arrays<T, ITYPE>(fa_path.c_str(), &locs, &vals, &nr, &nc, &nz);
        Mat M; M.name = "FA"; M.n = nr; M.m = nc;
        std::vector<std::pair<std::pair<ITYPE, ITYPE>, T>> entries;
        for ( ITYPE i = 0; i < nz; i++ ) { entries.push_back({ locs[i], vals[i] }); }
        std::sort(entries.begin(), entries.end());
        for ( auto &e : entries ) { M.e.push_back(e.first); M.v.push_back(e.second); }
        delete[] locs;
        delete[] vals;
        mats.push_back(M);
    }

    for ( auto &M : mats ) {
        for ( ITYPE K : { 32, 40, 128 } ) {
            run_matrix(M, K);
        }
    }

    std::printf("%d failure%s\n", failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
