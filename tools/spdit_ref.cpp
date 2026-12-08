// Test harness: read coords + window params, write calcWindowPartition result.
#include "Modules/Diffusion/SparseDit.hpp"
#include <cstdio>
#include <fstream>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) return 2;
    std::ifstream in(argv[1]);
    int n, window, shift;
    if (!(in >> n >> window >> shift)) return 3;
    std::vector<ofc::spdit::Coord> coords(n);
    for (int i = 0; i < n; i++) in >> coords[i].batch >> coords[i].x >> coords[i].y >> coords[i].z;
    ofc::spdit::WindowCache wc;
    ofc::spdit::calcWindowPartition(coords, window, shift, wc, 1);
    std::ofstream out(argv[2]);
    out << wc.fwd.size() << ' ';
    for (auto v : wc.fwd) out << v << ' ';
    out << '\n' << wc.bwd.size() << ' ';
    for (auto v : wc.bwd) out << v << ' ';
    out << '\n' << wc.seqLens.size() << ' ';
    for (auto v : wc.seqLens) out << v << ' ';
    out << '\n';
    return 0;
}
