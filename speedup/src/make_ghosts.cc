// Append FastJet's own area ghosts to an existing fixed-size event sample.
// Usage: make_ghosts input.bin output.bin events area [first_event]
#include "common.hh"
#include "fastjet/GhostedAreaSpec.hh"
#include <fstream>

int main(int argc, char **argv) {
  if (argc < 5 || argc > 6) return 2;
  Events input;
  const int count = std::atoi(argv[3]), first = argc==6 ? std::atoi(argv[5]) : 0;
  const double area = std::atof(argv[4]);
  if (!input.load(argv[1]) || count<=0 || first<0 || count>input.nev-first || !(area>0)) return 2;
  fastjet::GhostedAreaSpec spec(5.0, 1, area);
  std::ofstream out(argv[2], std::ios::binary);
  const int header[2] = {count, input.n+spec.n_ghosts()};
  out.write(reinterpret_cast<const char*>(header), sizeof(header));
  for (int i=first; i<first+count; ++i) {
    std::vector<fastjet::PseudoJet> ghosts;
    spec.with_fixed_seed({12345+i, 67890+i}).add_ghosts(ghosts);
    if (int(ghosts.size())!=spec.n_ghosts()) return 3;
    out.write(reinterpret_cast<const char*>(input.ev(i)), 4*input.n*sizeof(double));
    for (const auto &p : ghosts) {
      const double v[] = {p.px(),p.py(),p.pz(),p.E()};
      out.write(reinterpret_cast<const char*>(v), sizeof(v));
    }
  }
  out.close();
  return out ? 0 : 1;
}
