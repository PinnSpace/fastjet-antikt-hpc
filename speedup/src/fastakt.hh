#pragma once
// The CPU engines behind one interface: picks the fastest one for the size of the events and R.
// All of them give the same, exact anti-kt clustering.
#include "fastakt_batch3.hh"

namespace fakt {

// one clustered event; valid until the next run() of the engine that made it
struct Result {
  int n, njets;
  const int * label;                                  // label[i] is the jet of particle i
  const int * jet_id;
  const double * momenta[2];                          // of the particles and of the merged jets
  // px, py, pz, E of jet j
  const double * jet(int j) const {const int id = jet_id[j]; return momenta[id >= n] + 4*size_t(id);}
};

class Engine {
public:
  // How many events of n particles to hand to run() together when this many threads are at work.
  // Eight larger events per thread, on many threads, would overflow the shared cache.
  static int group(int n, double R, int threads) {
    return n <= max_n_lockstep || (small(n, R) && (n <= 700 || threads <= 2)) ? 8 : 1;
  }

  // Clusters p[i], i < count <= 8: n[i] particles as px, py, pz, E. Calls done(i, result) for each.
  template<class F> void run(const double * const * p, const int * n, int count, double R, F && done) {
    int largest = 0;
    for (int i = 0; i < count; i++) largest = std::max(largest, n[i]);
    if (R*R <= max_R2 && largest <= max_n_lockstep && count >= 4) {
      _lockstep.run(p, n, count, R);
      for (int i = 0; i < count; i++) {
        const faktc::Event & e = _lockstep.ev[i];
        done(i, Result{n[i], e.njets, e.label.p, e.jet_id.p, {e.P.p, e.P.p}});
      }
    } else if (R*R <= max_R2 && small(largest, R)) {
      _interleaved.run(p, n, count, R);
      for (int i = 0; i < count; i++) {
        const faktd::Event & e = _interleaved.ev[i];
        done(i, Result{n[i], e.njets, e.label.p, e.jet_id.p, {e.at[0], e.at[1]}});
      }
    } else {
      for (int i = 0; i < count; i++) {
        _single.run(p[i], n[i], R);
        done(i, Result{n[i], _single.njets, _single.label.p, _single.jet_id.p, {_single.P.p, _single.P.p}});
      }
    }
  }

private:
  static constexpr int max_n_lockstep = 300;          // measured crossovers
  static constexpr double max_R2 = 1.7;
  static bool small(int n, double R) {return n <= 2000 && n*R*R < 700;}

  faktc::Batch8 _lockstep;                            // small events
  faktd::Batch _interleaved;                          // medium ones, and small ones that come alone
  fakt5::Clusterer _single;                           // large ones
};

} // namespace fakt
