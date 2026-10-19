// reader_conformance: Matrix Market reader (Reader.h) against small files with
// known outcomes.
//
// Every case is an inline .mtx text (fields and symmetries, CRLF, blank and
// very long comments, 0-based indices, upper-case banners, diagonal-only,
// duplicates, malformed files) with an expected outcome: either "fatal" or
// (nrows, ncols, nnz after mirroring, and the sorted (row, col, value) list). Pattern files expect the synthetic
// draws: the i-th stored line gets (rand() % SYNTHETIC_VALUE_RANGE) / range
// after srand(1), its mirror the same value.
//
// The reader reports errors with std::exit(EXIT_FAILURE), so each case runs
// in a fork()ed child (POSIX), which checks the result itself: exit 0 on a
// match, 3 on a mismatch; a fatal error is status 1 with "FATAL" in its
// output. A crash (signal) fails the case. Forking keeps the reader free of
// test hooks.
//
// Build and run (from a configured build directory):
//   make reader_conformance && ./reader_conformance [scratch dir]
//   ctest -R reader_conformance --output-on-failure   (or: make check)
// The case files are written to the scratch directory (default: a fresh
// directory under $TMPDIR or /tmp). Exit status 0 = every case as expected.

#include "config.h"
#include "Reader.h"

#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

using I = int32_t;

struct Entry {
    I r, c;
    double v;   // ignored when draw >= 0
    int draw;   // pattern files: index of the synthetic draw, else -1
};

static Entry E(I r, I c, double v) { return Entry{r, c, v, -1}; }
static Entry P(I r, I c, int draw) { return Entry{r, c, 0.0, draw}; }

enum class Reader { MtxDouble, MtxFloat, Smtx, HeaderOnly };

struct Case {
    std::string name;
    std::string text;
    bool fatal;
    I nrows = 0, ncols = 0, nnz = 0;   // nnz: after mirroring (HeaderOnly: as stored)
    std::vector<Entry> entries;
    Reader reader = Reader::MtxDouble;
    std::string ext = ".mtx";
};

static Case ok(std::string name, std::string text, I nr, I nc, I nz, std::vector<Entry> e,
               Reader rd = Reader::MtxDouble)
{
    Case c; c.name = name; c.text = text; c.fatal = false;
    c.nrows = nr; c.ncols = nc; c.nnz = nz; c.entries = e; c.reader = rd;
    return c;
}

static Case fatal(std::string name, std::string text, Reader rd = Reader::MtxDouble)
{
    Case c; c.name = name; c.text = text; c.fatal = true; c.reader = rd;
    return c;
}

static std::string crlf(const std::string &s)
{
    std::string out;
    for ( char ch : s ) { if ( ch == '\n' ) { out += "\r\n"; } else { out += ch; } }
    return out;
}

static std::vector<Case> make_cases()
{
    std::vector<Case> cs;
    const std::string long_comment = "%" + std::string(10000, 'x') + "\n";

    // ---- accepted --------------------------------------------------------
    cs.push_back(ok("general_real",
        "%%MatrixMarket matrix coordinate real general\n"
        "% a comment\n"
        "3 4 5\n"
        "1 1 1.5\n"
        "1 4 -1\n"
        "2 2 2.5e-3\n"
        "3 1 -1.0E+2\n"
        "3 4 0\n",
        3, 4, 5, {E(0,0,1.5), E(0,3,-1), E(1,1,2.5e-3), E(2,0,-100), E(2,3,0)}));

    cs.push_back(ok("integer_field",
        "%%MatrixMarket matrix coordinate integer general\n"
        "2 2 2\n"
        "1 2 7\n"
        "2 1 -3\n",
        2, 2, 2, {E(0,1,7), E(1,0,-3)}));

    cs.push_back(ok("symmetric_real",
        "%%MatrixMarket matrix coordinate real symmetric\n"
        "3 3 4\n"
        "1 1 4.0\n"
        "2 1 1.0\n"
        "3 2 -2.0\n"
        "3 3 5.0\n",
        3, 3, 6, {E(0,0,4), E(0,1,1), E(1,0,1), E(1,2,-2), E(2,1,-2), E(2,2,5)}));

    cs.push_back(ok("skew_symmetric",   // mirrored with the opposite sign
        "%%MatrixMarket matrix coordinate real skew-symmetric\n"
        "3 3 2\n"
        "2 1 5.0\n"
        "3 2 -2.0\n",
        3, 3, 4, {E(0,1,-5), E(1,0,5), E(1,2,2), E(2,1,-2)}));

    cs.push_back(ok("hermitian_complex",   // real part, mirrored
        "%%MatrixMarket matrix coordinate complex hermitian\n"
        "3 3 4\n"
        "1 1 0.9614 0.0000\n"
        "2 1 0.2899 0.7671\n"
        "3 2 0.1955 -0.4677\n"
        "3 3 0.6314 0.0000\n",
        3, 3, 6, {E(0,0,0.9614), E(0,1,0.2899), E(1,0,0.2899), E(1,2,0.1955), E(2,1,0.1955), E(2,2,0.6314)}));

    cs.push_back(ok("hermitian_mixed_case",
        "%%MatrixMarket matrix coordinate complex Hermitian\n"
        "2 2 2\n"
        "1 1 0.4634 0.0000\n"
        "2 1 0.0981 0.6417\n",
        2, 2, 3, {E(0,0,0.4634), E(0,1,0.0981), E(1,0,0.0981)}));

    cs.push_back(ok("complex_general",
        "%%MatrixMarket matrix coordinate complex general\n"
        "2 3 2\n"
        "1 3 -0.5 2.0\n"
        "2 1 3.25 -1.0\n",
        2, 3, 2, {E(0,2,-0.5), E(1,0,3.25)}));

    cs.push_back(ok("complex_symmetric",
        "%%MatrixMarket matrix coordinate complex symmetric\n"
        "2 2 2\n"
        "1 1 0.5750 0.0000\n"
        "2 1 0.9076 0.3104\n",
        2, 2, 3, {E(0,0,0.575), E(0,1,0.9076), E(1,0,0.9076)}));

    cs.push_back(ok("pattern_general",
        "%%MatrixMarket matrix coordinate pattern general\n"
        "4 4 4\n"
        "1 2\n"
        "2 3\n"
        "3 4\n"
        "4 1\n",
        4, 4, 4, {P(0,1,0), P(1,2,1), P(2,3,2), P(3,0,3)}));

    cs.push_back(ok("pattern_symmetric_upper_case_banner",
        "%%MATRIXMARKET MATRIX COORDINATE PATTERN SYMMETRIC\n"
        "3 3 2\n"
        "2 1\n"
        "3 3\n",
        3, 3, 3, {P(0,1,0), P(1,0,0), P(2,2,1)}));

    cs.push_back(ok("mixed_case_banner",
        "%%MatrixMarket Matrix Coordinate Real General\n"
        "2 2 1\n"
        "2 2 3.0\n",
        2, 2, 1, {E(1,1,3)}));

    cs.push_back(ok("crlf_line_endings",
        crlf("%%MatrixMarket matrix coordinate real symmetric\n"
             "% windows file\n"
             "3 3 2\n"
             "2 1 1.5\n"
             "3 3 -2\n"),
        3, 3, 3, {E(0,1,1.5), E(1,0,1.5), E(2,2,-2)}));

    cs.push_back(ok("crlf_pattern",
        crlf("%%MatrixMarket matrix coordinate pattern general\n"
             "2 2 2\n"
             "1 1\n"
             "2 2\n"),
        2, 2, 2, {P(0,0,0), P(1,1,1)}));

    cs.push_back(ok("blank_and_empty_comments",
        "%%MatrixMarket matrix coordinate integer general\n"
        "%\n"
        "\n"
        "% late comment\n"
        "   \n"
        "3 3 2\n"
        "\n"
        "1 1 7\n"
        "  3   2\t  -4  \n"
        "\n",
        3, 3, 2, {E(0,0,7), E(2,1,-4)}));

    cs.push_back(ok("long_comment",   // > 255 chars
        "%%MatrixMarket matrix coordinate real general\n"
        "%short\n" + long_comment + "% second\n"
        "3 3 2\n"
        "1 1 1.0\n"
        "3 3 3.0\n",
        3, 3, 2, {E(0,0,1), E(2,2,3)}));

    cs.push_back(ok("long_comment_header_only",   // parse_matrix_header shares the parser
        "%%MatrixMarket matrix coordinate pattern symmetric\n" + long_comment +
        "5 6 3\n"
        "2 1\n"
        "3 3\n"
        "5 1\n",
        5, 6, 3, {}, Reader::HeaderOnly));

    cs.push_back(ok("diagonal_only_symmetric",
        "%%MatrixMarket matrix coordinate real symmetric\n"
        "3 3 3\n"
        "1 1 1\n"
        "2 2 2\n"
        "3 3 3\n",
        3, 3, 3, {E(0,0,1), E(1,1,2), E(2,2,3)}));

    cs.push_back(ok("duplicates_kept",   // CSR keeps both copies
        "%%MatrixMarket matrix coordinate real general\n"
        "3 3 3\n"
        "1 1 1.0\n"
        "1 1 2.0\n"
        "2 3 4.0\n",
        3, 3, 3, {E(0,0,1), E(0,0,2), E(1,2,4)}));

    cs.push_back(ok("rectangular",
        "%%MatrixMarket matrix coordinate real general\n"
        "2 5 2\n"
        "2 5 1\n"
        "1 3 2\n",
        2, 5, 2, {E(0,2,2), E(1,4,1)}));

    cs.push_back(ok("large_value_double",   // fits double; overflows float (see below)
        "%%MatrixMarket matrix coordinate real general\n"
        "1 1 1\n"
        "1 1 1e300\n",
        1, 1, 1, {E(0,0,1e300)}));

    // ---- fatal -------------------------------------------------------------
    cs.push_back(fatal("array_format",
        "%%MatrixMarket matrix array real general\n"
        "2 2\n1.0\n2.0\n3.0\n4.0\n"));
    cs.push_back(fatal("missing_banner",
        "3 3 1\n1 1 1.0\n"));
    cs.push_back(fatal("empty_file", ""));
    cs.push_back(fatal("unknown_field",
        "%%MatrixMarket matrix coordinate double general\n1 1 1\n1 1 1.0\n"));
    cs.push_back(fatal("unknown_symmetry",
        "%%MatrixMarket matrix coordinate real lower\n1 1 1\n1 1 1.0\n"));
    cs.push_back(fatal("short_banner",
        "%%MatrixMarket matrix coordinate real\n1 1 1\n1 1 1.0\n"));
    cs.push_back(fatal("truncated",
        "%%MatrixMarket matrix coordinate real general\n"
        "3 3 4\n1 1 1.0\n2 2 2.0\n"));
    cs.push_back(fatal("more_lines_than_header_symmetric",
        "%%MatrixMarket matrix coordinate real symmetric\n"
        "3 3 2\n1 1 1.0\n2 1 2.0\n3 1 3.0\n3 2 3.0\n"));
    cs.push_back(fatal("more_lines_than_header_general",
        "%%MatrixMarket matrix coordinate pattern general\n"
        "2 2 1\n1 1\n2 2\n"));
    cs.push_back(fatal("nan_value",
        "%%MatrixMarket matrix coordinate real general\n"
        "3 3 3\n1 1 1.0\n2 3 nan\n3 3 4.0\n"));
    cs.push_back(fatal("inf_value",
        "%%MatrixMarket matrix coordinate real general\n"
        "2 2 2\n1 1 -inf\n2 2 1.0\n"));
    cs.push_back(fatal("overflow_value",
        "%%MatrixMarket matrix coordinate real general\n"
        "3 3 2\n1 1 1.0\n2 3 1e400\n"));
    cs.push_back(fatal("nan_complex_real_part",
        "%%MatrixMarket matrix coordinate complex general\n"
        "1 1 1\n1 1 nan 0.0\n"));
    cs.push_back(fatal("zero_based_index",
        "%%MatrixMarket matrix coordinate real general\n"
        "3 3 2\n0 1 1.0\n3 3 2.0\n"));
    cs.push_back(fatal("row_out_of_range",
        "%%MatrixMarket matrix coordinate real general\n"
        "3 3 1\n4 1 1.0\n"));
    cs.push_back(fatal("col_out_of_range",
        "%%MatrixMarket matrix coordinate pattern symmetric\n"
        "3 3 1\n3 4\n"));
    cs.push_back(fatal("missing_value",
        "%%MatrixMarket matrix coordinate real general\n"
        "2 2 2\n1 1 1.0\n2 2\n"));
    cs.push_back(fatal("missing_imaginary_part",
        "%%MatrixMarket matrix coordinate complex general\n"
        "2 2 1\n1 1 1.0\n"));
    cs.push_back(fatal("extra_token",
        "%%MatrixMarket matrix coordinate pattern general\n"
        "2 2 1\n1 1 1.0\n"));
    cs.push_back(fatal("fractional_index",
        "%%MatrixMarket matrix coordinate real general\n"
        "2 2 1\n1.5 1 1.0\n"));
    cs.push_back(fatal("garbage_value",
        "%%MatrixMarket matrix coordinate real general\n"
        "2 2 1\n1 1 abc\n"));
    cs.push_back(fatal("zero_nnz_header",
        "%%MatrixMarket matrix coordinate real general\n"
        "2 2 0\n"));
    cs.push_back(fatal("bad_size_line",
        "%%MatrixMarket matrix coordinate real general\n"
        "2 2\n1 1 1.0\n"));
    cs.push_back(fatal("skew_diagonal",
        "%%MatrixMarket matrix coordinate real skew-symmetric\n"
        "2 2 1\n1 1 1.0\n"));
    cs.push_back(fatal("float_overflow",   // 1e300 is finite in double, not in float
        "%%MatrixMarket matrix coordinate real general\n"
        "1 1 1\n1 1 1e300\n", Reader::MtxFloat));
    {
        Case c = fatal("smtx_not_supported",
            "3, 4, 4\n0 2 3 4\n1 3 0 2\n", Reader::Smtx);
        c.ext = ".smtx";
        cs.push_back(c);
    }
    return cs;
}

// ---------------------------------------------------------------------------
// Child side: read the file, compare, exit 0 (match) or 3 (mismatch).
// ---------------------------------------------------------------------------

template <typename T>
static int read_and_compare(const Case &c, const std::string &path)
{
    std::vector<double> draws;
    srand(1);
    for ( int i = 0; i < 64; i++ ) {
        draws.push_back((double) (((T) (rand() % SYNTHETIC_VALUE_RANGE)) / ((T) SYNTHETIC_VALUE_RANGE)));
    }
    srand(1);

    std::pair<I, I> *locs = nullptr;
    T *vals = nullptr;
    I nr = -1, nc = -1, nz = -1;
    if ( c.reader == Reader::Smtx ) {
        read_smtx_matrix_into_arrays<T, I>(path.c_str(), &locs, &vals, &nr, &nc, &nz);
    } else {
        read_mtx_matrix_into_arrays<T, I>(path.c_str(), &locs, &vals, &nr, &nc, &nz);
    }

    int bad = 0;
    if ( nr != c.nrows || nc != c.ncols || nz != c.nnz ) {
        std::printf("size: got %d x %d, %d entries; expected %d x %d, %d\n",
                    nr, nc, nz, c.nrows, c.ncols, c.nnz);
        bad = 1;
    }

    std::vector<std::tuple<I, I, double>> got, want;
    for ( I i = 0; i < nz; i++ ) { got.emplace_back(locs[i].first, locs[i].second, (double) vals[i]); }
    for ( const Entry &e : c.entries ) {
        want.emplace_back(e.r, e.c, e.draw >= 0 ? draws[e.draw] : (double) (T) e.v);
    }
    std::sort(got.begin(), got.end());
    std::sort(want.begin(), want.end());
    if ( got != want ) {
        std::printf("entries differ\n  got:");
        for ( auto &t : got ) { std::printf(" (%d,%d,%.17g)", std::get<0>(t), std::get<1>(t), std::get<2>(t)); }
        std::printf("\n  want:");
        for ( auto &t : want ) { std::printf(" (%d,%d,%.17g)", std::get<0>(t), std::get<1>(t), std::get<2>(t)); }
        std::printf("\n");
        bad = 1;
    }
    delete[] locs;
    delete[] vals;
    return bad ? 3 : 0;
}

static int run_child(const Case &c, const std::string &path)
{
    switch ( c.reader ) {
        case Reader::MtxFloat:
            return read_and_compare<float>(c, path);
        case Reader::HeaderOnly: {
            I nr = -1, nc = -1, nz = -1;
            parse_matrix_header<double, I>(path.c_str(), &nr, &nc, &nz);
            if ( nr != c.nrows || nc != c.ncols || nz != c.nnz ) {
                std::printf("header: got %d %d %d, expected %d %d %d\n", nr, nc, nz, c.nrows, c.ncols, c.nnz);
                return 3;
            }
            return 0;
        }
        default:
            return read_and_compare<double>(c, path);
    }
}

// ---------------------------------------------------------------------------
// Parent side
// ---------------------------------------------------------------------------

static std::string slurp(const std::string &path)
{
    std::ifstream in(path);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

int main(int argc, char **argv)
{
    std::string dir;
    if ( argc > 1 ) {
        dir = argv[1];
        mkdir(dir.c_str(), 0755);
    } else {
        const char *tmp = std::getenv("TMPDIR");
        std::string templ = std::string(tmp && *tmp ? tmp : "/tmp") + "/reader_conformance.XXXXXX";
        std::vector<char> buf(templ.begin(), templ.end());
        buf.push_back('\0');
        if ( !mkdtemp(buf.data()) ) { std::perror("mkdtemp"); return EXIT_FAILURE; }
        dir = buf.data();
    }

    std::vector<Case> cases = make_cases();
    int failures = 0;

    for ( const Case &c : cases ) {
        std::string path = dir + "/reader_" + c.name + c.ext;
        std::string log = dir + "/reader_" + c.name + ".log";
        {
            std::ofstream out(path, std::ios::binary);
            out << c.text;
        }

        std::fflush(stdout);
        std::fflush(stderr);
        pid_t pid = fork();
        if ( pid < 0 ) { std::perror("fork"); return EXIT_FAILURE; }
        if ( pid == 0 ) {
            int fd = open(log.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
            if ( fd >= 0 ) { dup2(fd, 1); dup2(fd, 2); close(fd); }
            int rc = run_child(c, path);
            std::fflush(stdout);
            std::fflush(stderr);
            _exit(rc);
        }

        int status = 0;
        waitpid(pid, &status, 0);
        std::string out = slurp(log);

        bool pass;
        std::string why;
        if ( WIFSIGNALED(status) ) {
            pass = false;
            why = "crashed with signal " + std::to_string(WTERMSIG(status));
        } else {
            int code = WEXITSTATUS(status);
            bool reported_fatal = (code == EXIT_FAILURE) && out.find("FATAL") != std::string::npos;
            if ( c.fatal ) {
                pass = reported_fatal;
                why = code == 0 ? "accepted a file that must be rejected"
                                : "exit status " + std::to_string(code) + " without a FATAL message";
            } else {
                pass = (code == 0);
                why = code == 3 ? "result differs" : "rejected (exit status " + std::to_string(code) + ")";
            }
        }

        std::printf("[%s] %-40s %s\n", pass ? "ok  " : "FAIL", c.name.c_str(),
                    c.fatal ? "(expect FATAL)" : "");
        if ( !pass ) {
            failures++;
            std::printf("       %s\n       --- child output ---\n%s\n", why.c_str(), out.c_str());
        }
    }

    std::printf("reader_conformance: %zu cases, %d failed (files in %s)\n", cases.size(), failures, dir.c_str());
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
