// Validate both paths against FastJet. Each file includes explicit ghosts.
// The last two trials permute the grid to exercise layout rejection.
#include "common.hh"
#include "fastakt.hh"
#include "fastjet/ClusterSequence.hh"
#include <stdexcept>
using namespace fastjet;

int main(int argc, char **argv) {
  if (argc<2) return 2;
  ClusterSequence::set_fastjet_banner_stream(nullptr);
  fakt::Engine engine;
  fakt::GhostGrid grid;
  fakt5::Clusterer single;
  long accepted=0, rejected=0, jets=0;
  for (int a=1; a<argc; ++a) {
    Events e;
    if (!e.load(argv[a]) || e.n<4 || e.nev<2) return 2;
    for (int i=0; i<e.nev+2; ++i) {
      const double R=i>=e.nev ? 0.4 : 0.25+0.9*((i*31)%101)/100.;
      const double *p=e.ev(i%e.nev);
      std::vector<double> changed;
      if (i>=e.nev) {
        changed.assign(p,p+4*e.n);
        const int other=i==e.nev?e.n-2:e.n/2;
        for (int j=0;j<4;++j) std::swap(changed[4*(e.n-1)+j],changed[4*other+j]);
        p=changed.data();
      }
      bool used=grid.run(single,p,e.n,R);
      if (used && i>=e.nev) throw std::runtime_error("permuted grid accepted");
      if (used) ++accepted; else ++rejected;
      std::vector<PseudoJet> input;
      for (int j=0;j<e.n;++j) input.emplace_back(p[4*j],p[4*j+1],p[4*j+2],p[4*j+3]);
      ClusterSequence cs(input,JetDefinition(antikt_algorithm,R));
      const auto ref=cs.inclusive_jets();
      const auto label=cs.particle_jet_indices(ref);
      engine.run(&p,&e.n,1,R,[&](int,const fakt::Result &r){
        if (r.njets!=int(ref.size())) throw std::runtime_error("jet count mismatch");
        std::vector<int> map(r.njets,-1), inverse(r.njets,-1);
        for (int j=0;j<e.n;++j) {
          int x=label[j], y=r.label[j];
          if (y<0 || y>=r.njets || (map[x]>=0 && map[x]!=y) || (inverse[y]>=0 && inverse[y]!=x))
            throw std::runtime_error("constituent mismatch");
          if (map[x]>=0) continue;
          map[x]=y; inverse[y]=x;
          for (int k=0;k<4;++k)
            if (ref[x][k]!=r.jet(y)[k]) throw std::runtime_error("momentum mismatch");
          ++jets;
        }
      });
    }
  }
  printf("Grid path %ld, ordinary path %ld, identical jets %ld\n",accepted,rejected,jets);
  return accepted && rejected ? 0 : 1;
}
