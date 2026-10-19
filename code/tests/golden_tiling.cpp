// golden_tiling: regression test for the tiler and the ATM built from it.
//
// Tiles deterministic synthetic matrices with the configuration run-rassm.sh
// uses for the paper (64 x 64 residue, --cache-split 4, --oi-aware 1,
// spatial volumes) and with the temporal and --oi-aware 0 options, at
// K = 32 and 256, and hashes per run:
//   tiling  every panel's row range and every tile's column range, non-zeros,
//           active rows and active columns, as the tiler returns them;
//   atm     the ATM built from that tiling: the long-row segments, the tiles
//           left after the long-row collapse, and the tile row pointers.
// The hashes are compared with tests/golden_tiling.txt, so any change to
// where panels or tiles are cut shows up as a mismatch naming the matrix
// and the configuration.
//
// After an intended change to the tiling, regenerate the file and say in the
// commit message which entries changed and why:
//     ./golden_tiling --update <source>/code/tests/golden_tiling.txt
// `-v` shows the tiler's status output.
#include "tiler_common.h"

#include <cinttypes>
#include <fstream>
#include <map>
#include <set>
#include <sstream>

using namespace tiler_test;

static void hash_panels(Hash &h, const std::vector<panel_t> &panels)
{
    h.add((int64_t) panels.size());
    for ( const auto &P : panels ) {
        h.add(P.start_row); h.add(P.end_row);
        h.add((int64_t) P.tiles.size());
        for ( const auto &t : P.tiles ) {
            h.add(t.col_start); h.add(t.col_end); h.add(t.nnzs); h.add(t.nacs); h.add(t.nars);
        }
    }
}

static std::string hex(uint64_t x)
{
    char b[32];
    std::snprintf(b, sizeof(b), "%016" PRIx64, x);
    return b;
}

int main(int argc, char **argv)
{
    std::string golden_path, update_path;
    for ( int i = 1; i < argc; i++ ) {
        std::string a = argv[i];
        if ( a == "--update" && i + 1 < argc ) { update_path = argv[++i]; }
        else if ( a != "-v" ) { golden_path = a; }
    }
    if ( golden_path.empty() && update_path.empty() ) {
        std::fprintf(stdout, "usage: %s <golden file> | --update <golden file> [-v]\n", argv[0]);
        return 2;
    }
    quiet_stderr(argc, argv);
    omp_set_num_threads(4);

    struct MatSpec { const char *kind; ITYPE n, m; };
    const std::vector<MatSpec> mats = {
        { "unif", 150000, 150000 }, { "band", 40000, 40000 }, { "hub", 40000, 40000 },
        { "plaw", 40000, 60000 }, { "local", 40000, 40000 }, { "gaps", 40000, 40000 },
    };
    std::vector<Config> cfgs;
    { Config c; c.name = "paper"; cfgs.push_back(c); }
    { Config c; c.name = "temporal-output"; c.tout = true; cfgs.push_back(c); }
    { Config c; c.name = "temporal-input"; c.tin = true; cfgs.push_back(c); }
    { Config c; c.name = "temporal-both"; c.tin = true; c.tout = true; cfgs.push_back(c); }
    { Config c; c.name = "no-oi"; c.oi = false; cfgs.push_back(c); }

    std::vector<std::string> lines;
    for ( auto &ms : mats ) {
        Mat M = gen(ms.kind, ms.n, ms.m, 11);
        for ( ITYPE K : { 32, 256 } ) {
            for ( auto c : cfgs ) {
                c.feature = K;
                auto panels = run_tiler(M, c);
                Hash ht; hash_panels(ht, panels);
                size_t ntiles = 0;
                for ( auto &p : panels ) { ntiles += p.tiles.size(); }

                std::vector<std::pair<ITYPE, ITYPE>> locs(M.e.begin(), M.e.end());
                std::vector<T> vals(M.v.begin(), M.v.end());
                ATM<T, ITYPE> A(M.n, M.m, (ITYPE) M.e.size(), locs.data(), vals.data(), panels);
                Hash ha;
                ha.add(A.run_special ? 1 : 0); ha.add(A.special_count);
                for ( ITYPE s = 0; s < A.special_count; s++ ) { ha.add(A.special_row_ndx[s]); ha.add(A.special_ptr[s]); }
                hash_panels(ha, panels);        // after the long-row collapse
                for ( ITYPE p = 0; p <= A.num_panels; p++ ) { ha.add(A.panel_ptr[p]); ha.add(A.panel_offset[p]); }
                for ( ITYPE i = 0; i <= A.panel_offset[A.num_panels]; i++ ) { ha.add(A.tile_row_ptr[i]); }

                std::ostringstream os;
                os << ms.kind << " " << c.name << " K=" << K << " tiling=" << hex(ht.h) << " atm=" << hex(ha.h)
                   << " panels=" << panels.size() << " tiles=" << ntiles << " longrow=" << A.special_count;
                lines.push_back(os.str());
                std::fprintf(stdout, "%s\n", os.str().c_str());
            }
        }
    }

    if ( !update_path.empty() ) {
        std::ofstream out(update_path);
        out << "# Golden hashes for tests/golden_tiling.cpp: <matrix> <config> K=<K> tiling=<hash> atm=<hash> (counts for reference)\n";
        out << "# Regenerate only for an intended tiling change: ./golden_tiling --update <this file>\n";
        for ( auto &l : lines ) { out << l << "\n"; }
        std::printf("wrote %zu entries to %s\n", lines.size(), update_path.c_str());
        return out ? 0 : 1;
    }

    auto key_of = [](const std::string &l) {
        std::istringstream is(l); std::string a, b, k; is >> a >> b >> k; return a + " " + b + " " + k;
    };
    auto field = [](const std::string &l, const std::string &name) {
        auto p = l.find(name + "="); if ( p == std::string::npos ) { return std::string(); }
        auto e = l.find(' ', p); return l.substr(p + name.size() + 1, e == std::string::npos ? std::string::npos : e - p - name.size() - 1);
    };
    std::map<std::string, std::string> golden;
    std::ifstream in(golden_path);
    if ( !in ) { std::printf("cannot read golden file %s\n", golden_path.c_str()); return 2; }
    for ( std::string l; std::getline(in, l); ) { if ( !l.empty() && l[0] != '#' ) { golden[key_of(l)] = l; } }

    long bad = 0;
    std::set<std::string> produced;
    for ( auto &l : lines ) {
        auto k = key_of(l);
        produced.insert(k);
        auto it = golden.find(k);
        if ( it == golden.end() ) { std::printf("MISSING  %s (not in the golden file)\n", l.c_str()); bad++; continue; }
        bool t_ok = field(l, "tiling") == field(it->second, "tiling");
        bool a_ok = field(l, "atm") == field(it->second, "atm");
        if ( t_ok && a_ok ) { continue; }
        bad++;
        std::printf("CHANGED  %s:%s%s\n   golden %s\n   now    %s\n", k.c_str(), t_ok ? "" : " tiling", a_ok ? "" : " atm",
                    it->second.c_str(), l.c_str());
    }
    for ( auto &g : golden ) {
        if ( !produced.count(g.first) ) { std::printf("STALE    %s (in the golden file, not produced)\n", g.second.c_str()); bad++; }
    }
    std::printf("%zu runs, %ld mismatches\n", lines.size(), bad);
    return bad ? 1 : 0;
}
