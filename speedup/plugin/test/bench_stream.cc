// Compare repeated eight-thread calls using the same PseudoJet inputs.
// Link the previous plugin compiled with -Dfastakt=previous.
#include "../fastakt/AntiKtPlugin.hh"
#include "../../src/common.hh"
#undef FASTAKT_ANTIKTPLUGIN_HH
#define fastakt previous
#include "../fastakt/AntiKtPlugin.hh"
#undef fastakt
#include <omp.h>
#include <stdexcept>

using namespace fastjet;
using Batch = std::vector<std::vector<PseudoJet>>;

template<class Event>
static void verify(const Event &event, const ClusterSequence &reference) {
  auto jets=reference.inclusive_jets();
  auto labels=reference.particle_jet_indices(jets);
  if (event.jets.size()!=jets.size() || event.jet_of_particle.size()!=labels.size())
    throw std::runtime_error("size mismatch");
  std::vector<int> map(jets.size(),-1), inverse(jets.size(),-1);
  for (size_t i=0; i<labels.size(); ++i) {
    int a=labels[i], b=event.jet_of_particle[i];
    if (b<0 || size_t(b)>=jets.size() || (map[a]!=-1 && map[a]!=b) ||
        (inverse[b]!=-1 && inverse[b]!=a))
      throw std::runtime_error("constituent mismatch");
    if (map[a]!=-1) continue;
    map[a]=b;
    inverse[b]=a;
    for (int j=0; j<4; ++j)
      if (jets[a][j]!=event.jets[b][j]) throw std::runtime_error("momentum mismatch");
  }
}

static size_t native(const Batch &batch, double R) {
  size_t count = 0;
  JetDefinition jd(antikt_algorithm, R);
  #pragma omp parallel for num_threads(8) schedule(dynamic,1) reduction(+:count)
  for (size_t i=0; i<batch.size(); ++i)
    count += ClusterSequence(batch[i], jd).inclusive_jets().size();
  return count;
}

template<class Output>
static size_t count_jets(const Output &out) {
  size_t count = 0;
  for (const auto &e : out) count += e.jets.size();
  return count;
}

int main(int argc, char **argv) {
  ClusterSequence::set_fastjet_banner_stream(nullptr);
  if (argc<2 || omp_get_proc_bind()!=omp_proc_bind_false) return 2;
  puts("N R batch calls FastJet_us previous_us current_us vs_previous vs_FastJet");
  for (int a=1; a<argc; ++a) {
    Events file;
    if (!file.load(argv[a])) return 3;
    for (int size : {8, 16, 32, 64, 256}) {
      if (size > file.nev || size*file.n>300000) continue;
      const int calls = std::min(file.nev/size, 8);
      std::vector<Batch> inputs(calls, Batch(size));
      for (int c=0; c<calls; ++c) for (int e=0; e<size; ++e) {
        auto &event = inputs[c][e];
        event.reserve(file.n);
        for (int i=0; i<file.n; ++i) {
          const double *p=file.ev(c*size+e)+4*i;
          event.emplace_back(p[0],p[1],p[2],p[3]);
        }
      }
      for (double R : {0.4, 0.8}) {
        for (const Batch &batch : inputs) {
          const auto old=previous::cluster_events(batch,R,0,8);
          const auto current=fastakt::cluster_events(batch,R,0,8);
          for (size_t i=0; i<batch.size(); ++i) {
            const ClusterSequence ref(batch[i],JetDefinition(antikt_algorithm,R));
            verify(old[i],ref);
            verify(current[i],ref);
          }
        }
        std::vector<double> t[3];
        size_t expected = 0;
        for (int round=-1; round<15; ++round) for (int j=0; j<3; ++j) {
          const int k=(round+1+j)%3;
          const double start=now();
          size_t total=0;
          for (const Batch &batch : inputs) {
            if (k==0) total+=native(batch,R);
            if (k==1) total+=count_jets(previous::cluster_events(batch,R,0,8));
            if (k==2) total+=count_jets(fastakt::cluster_events(batch,R,0,8));
          }
          const double us=(now()-start)*1e6/(size*calls);
          if (!expected) expected=total;
          if (total!=expected) throw std::runtime_error("jet count mismatch");
          if (round>=0) t[k].push_back(us);
        }
        double fj=median(t[0]), old=median(t[1]), cur=median(t[2]);
        printf("%d %.1f %d %d %.4f %.4f %.4f %.3f %.3f\n",
               file.n,R,size,calls,fj,old,cur,old/cur,fj/cur);
        fflush(stdout);
      }
    }
  }
}
