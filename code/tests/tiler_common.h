// Shared by the tiler and kernel tests: deterministic synthetic matrices, the
// tiler run with a given configuration, and a small hash.
#ifndef TILER_COMMON_H
#define TILER_COMMON_H

#include "Residue.h"
#include "matrices/ATM.h"
#include "matrices/CSC.h"
#include "matrices/CSR.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

namespace tiler_test {

using T = double;

struct Mat {
    std::string name;
    ITYPE n = 0, m = 0;
    std::vector<std::pair<ITYPE, ITYPE>> e;     // sorted, duplicate-free
    std::vector<T> v;                           // one value per entry
};

// Only std::mt19937's raw output is used (its sequence is fixed by the
// standard); the <random> distributions are implementation-defined and would
// make the hashes depend on the standard library.
inline Mat gen(const std::string &kind, ITYPE n, ITYPE m, unsigned seed)
{
    std::mt19937 rng(seed);
    std::set<std::pair<ITYPE, ITYPE>> s;
    auto u01 = [&]() { return (double) (rng() % 1000000u) / 1000000.0; };
    if ( kind == "unif" ) {             // 8 uniform non-zeros per row
        for ( ITYPE r = 0; r < n; r++ ) for ( int k = 0; k < 8; k++ ) s.insert({ r, (ITYPE) (rng() % (unsigned) m) });
    } else if ( kind == "band" ) {      // banded, every third column of a half-width-20 band
        for ( ITYPE r = 0; r < n; r++ ) for ( ITYPE c = std::max<ITYPE>(0, r - 20); c < std::min<ITYPE>(m, r + 21); c += 3 ) s.insert({ r, c });
    } else if ( kind == "hub" ) {       // 4 per row plus two long rows (one full, one half)
        for ( ITYPE r = 0; r < n; r++ ) for ( int k = 0; k < 4; k++ ) s.insert({ r, (ITYPE) (rng() % (unsigned) m) });
        for ( ITYPE c = 0; c < m; c++ ) s.insert({ 5, c });
        for ( ITYPE c = 0; c < m; c += 2 ) s.insert({ n / 2 + 3, c });
    } else if ( kind == "plaw" ) {      // power-law column popularity, 1-30 per row
        for ( ITYPE r = 0; r < n; r++ ) {
            int deg = 1 + (int) (rng() % 30u);
            for ( int k = 0; k < deg; k++ ) {
                double u = u01();
                ITYPE c = (ITYPE) (m * u * u * u);
                s.insert({ r, std::min<ITYPE>(c, m - 1) });
            }
        }
    } else if ( kind == "local" ) {     // 8 per row from a 2048-column window around the row
        for ( ITYPE r = 0; r < n; r++ ) for ( int k = 0; k < 8; k++ ) {
            ITYPE c = r * (int64_t) m / n + (ITYPE) (rng() % 2048u) - 1024;
            s.insert({ r, std::min<ITYPE>(std::max<ITYPE>(c, 0), m - 1) });
        }
    } else if ( kind == "gaps" ) {      // empty row blocks between populated ones
        for ( ITYPE r = 0; r < n; r++ ) {
            if ( (r / 640) % 3 == 1 ) { continue; }
            for ( int k = 0; k < 6; k++ ) s.insert({ r, (ITYPE) (rng() % (unsigned) m) });
        }
    } else {
        std::fprintf(stderr, "unknown matrix kind %s\n", kind.c_str());
        std::exit(2);
    }
    Mat M; M.name = kind; M.n = n; M.m = m; M.e.assign(s.begin(), s.end());
    // Values in [-1, 1), multiples of 1/1024, never 0.
    for ( size_t i = 0; i < M.e.size(); i++ ) {
        int k = (int) (rng() % 2048u) - 1024;
        M.v.push_back((T) (k == 0 ? 1 : k) / (T) 1024);
    }
    return M;
}

// The tiler's arguments; the defaults are run-rassm.sh's (the configuration
// of the paper), with a 1 MiB cache budget.
struct Config {
    std::string name;
    ITYPE feature = 256;
    ITYPE cache = 1048576;      // --targCache
    ITYPE cache_split = 4;      // --cache-split
    ITYPE Ri = 64, Rj = 64;
    bool tin = false, tout = false, oi = true;
};

inline std::vector<panel_t> run_tiler(const Mat &M, const Config &c)
{
    CACHE_NUM_WAYS = 8;     // --numways default
    ITYPE nnz = (ITYPE) M.e.size();
    std::vector<std::pair<ITYPE, ITYPE>> locs(M.e.begin(), M.e.end());
    std::vector<T> vals(M.v.begin(), M.v.end());
    CSR<T, ITYPE> *spm = new CSR<T, ITYPE>(M.n, M.m, nnz, locs.data(), vals.data());
    CSC<T, ITYPE> *csc = new CSC<T, ITYPE>(M.n, M.m, nnz, locs.data(), vals.data());
    static const std::string name = "test";
    Residue<T, ITYPE> *res = new Residue<T, ITYPE>(spm, csc, c.Ri, c.Rj, name, 1, (c.tin || c.tout));
    std::vector<panel_t> panels = res->adaptive_2d_greedy_Ti_greedy_Tj_tile_generator(c.feature, c.cache, c.cache_split, c.tin, c.tout, c.oi);
    delete res;
    delete csc;
    delete spm;
    return panels;
}

struct Hash {
    uint64_t h = 1469598103934665603ULL;    // FNV-1a
    void add(int64_t x)
    {
        for ( int i = 0; i < 8; i++ ) { h ^= (uint64_t) ((x >> (8 * i)) & 0xff); h *= 1099511628211ULL; }
    }
};

// The tiler and the matrix builders print status lines on stderr; keep the
// test output readable unless -v is given.
inline void quiet_stderr(int argc, char **argv)
{
    for ( int i = 1; i < argc; i++ ) { if ( std::string(argv[i]) == "-v" ) { return; } }
    int fd = open("/dev/null", O_WRONLY);
    if ( fd >= 0 ) { dup2(fd, 2); close(fd); }
}

} // namespace tiler_test

#endif // TILER_COMMON_H
