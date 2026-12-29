// Time per event, PseudoJets in and PseudoJets out: FastJet's anti-kt, the
// plugin, and cluster_events(). Interleaved rounds, medians.
// "move" is cluster_events(std::move(events), ...); its input is copied outside the timing.
// Usage: bench_plugin EVENTFILE...
#include "../fastakt/AntiKtPlugin.hh"
#include "../../src/common.hh"
#include <atomic>
#include <thread>

using namespace fastjet;
typedef std::vector<PseudoJet> Particles;

static size_t cluster_all(const std::vector<Particles> & events, const JetDefinition & jd, int nthreads) {
  std::atomic<size_t> next(0), njets(0);
  auto work = [&]() {
    size_t n = 0;
    for (size_t first; (first = next.fetch_add(8)) < events.size(); )
      for (size_t e = first; e < std::min(first + 8, events.size()); e++)
        n += ClusterSequence(events[e], jd).inclusive_jets().size();
    njets += n;
  };
  std::vector<std::thread> threads;
  for (int t = 1; t < nthreads; t++) threads.push_back(std::thread(work));
  work();
  for (std::thread & t : threads) t.join();
  return njets;
}

int main(int argc, char ** argv) {
  ClusterSequence::print_banner();
  printf("%5s %4s | us/event, 1 thread: %8s %8s %8s %8s | 8 threads: %8s %8s %8s %8s\n", "N", "R",
         "FastJet", "plugin", "batch", "move", "FastJet", "plugin", "batch", "move");
  for (int a = 1; a < argc; a++) {
    Events file;
    if (!file.load(argv[a])) return 2;
    std::vector<Particles> events(std::min(file.nev, std::max(100, std::min(1000, 300000 / file.n))));
    for (size_t e = 0; e < events.size(); e++)
      for (int i = 0; i < file.n; i++) {
        const double * p = file.ev(e) + 4*i;
        events[e].push_back(PseudoJet(p[0], p[1], p[2], p[3]));
      }
    for (double R : {0.4, 0.8}) {
      const fastakt::AntiKtPlugin plugin(R);
      const JetDefinition native(antikt_algorithm, R), mine(&plugin);
      std::vector<double> t[8];
      for (int round = -1; round < 7; round++)
        for (int k = 0; k < 8; k++) {
          const int nthreads = k < 4 ? 1 : 8;
          std::vector<Particles> copy;
          if (k % 4 == 3) copy = events;
          const double start = now();
          size_t njets = 0;
          if (k % 4 == 3) for (const fastakt::EventJets & e : fastakt::cluster_events(std::move(copy), R, 0.0, nthreads)) njets += e.jets.size();
          else if (k % 4 == 2) for (const fastakt::EventJets & e : fastakt::cluster_events(events, R, 0.0, nthreads)) njets += e.jets.size();
          else njets = cluster_all(events, k % 4 ? mine : native, nthreads);
          if (round >= 0 && njets) t[k].push_back((now() - start) / events.size() * 1e6);
        }
      double m[8];
      for (int k = 0; k < 8; k++) m[k] = median(t[k]);
      printf("%5d %4.1f |                    %9.2f %8.2f %8.2f %8.2f |            %8.2f %8.2f %8.2f %8.2f | %4.2fx %4.2fx %4.2fx, %4.2fx %4.2fx %4.2fx\n",
             file.n, R, m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[0]/m[1], m[0]/m[2], m[0]/m[3], m[4]/m[5], m[4]/m[6], m[4]/m[7]);
      fflush(stdout);
    }
  }
}
