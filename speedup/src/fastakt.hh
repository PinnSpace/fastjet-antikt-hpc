#pragma once
// The CPU engines behind one interface: picks the fastest one for the size of the events and R.
// All of them give the same, exact anti-kt clustering.
#include "fastakt_batch3.hh"
#include "fastakt_ghost.hh"

namespace fakt {

// one clustered event; valid until the next run() of the engine that made it
struct Result {
  int n, njets;
  const int * label;                                  // label[i] is the jet of particle i
  const int * jet_id;
  const double * momenta[2];                          // of the particles and of the merged jets
  int merged_base = 0;  // ID at momenta[1][0], n for separate merge storage
  // px, py, pz, E of jet j
  const double * jet(int j) const {const int id = jet_id[j]; return id<n ? momenta[0]+4*size_t(id) : momenta[1]+4*size_t(id-merged_base);}
};

class Engine {
public:
  enum class Path { lockstep, interleaved, single };

  // Decide from the largest event so mixed batches and partial groups are safe.
  static constexpr Path select(int n, double R, int count) {
    if (R*R > 1.7) return Path::single;
    if (n <= 300 && count >= 4) return Path::lockstep; // Round 3 SIMD
    if (n <= 2000 && n*R*R < 700) return Path::interleaved;
    return Path::single; // Round 4, with a shortlist for dense events
  }

  // How many events of n particles to hand to run() together when this many threads are at work.
  // Eight larger events per thread, on many threads, would overflow the shared cache.
  static constexpr int group(int n, double R, int threads) {
    return select(n, R, 8) != Path::single && (n <= 700 || threads <= 2) ? 8 : 1;
  }

  // Clusters p[i], i < count <= 8: n[i] particles as px, py, pz, E. Calls done(i, result) for each.
  template<class F> void run(const double * const * p, const int * n, int count, double R, F && done) {
    int largest = 0;
    for (int i = 0; i < count; i++) largest = std::max(largest, n[i]);
    const Path path = select(largest, R, count);
    if (path == Path::lockstep) {
      _lockstep.run(p, n, count, R);
      for (int i = 0; i < count; i++) {
        const faktc::Event & e = _lockstep.ev[i];
        done(i, Result{n[i], e.njets, e.label.p, e.jet_id.p, {e.P.p, e.P.p}});
      }
    } else if (path == Path::interleaved) {
      _interleaved.run(p, n, count, R);
      for (int i = 0; i < count; i++) {
        const faktd::Event & e = _interleaved.ev[i];
        done(i, Result{n[i], e.njets, e.label.p, e.jet_id.p, {e.in, e.M.p}, n[i]});
      }
    } else {
      for (int i = 0; i < count; i++) {
        if (_grid.run(_single,p[i],n[i],R)) {
          done(i,Result{n[i],_grid.njets,_grid.label.p,_grid.ids.p,{p[i],_grid.jets.p},n[i]});
          continue;
        }
        _single.run(p[i], n[i], R);
        done(i, Result{n[i], _single.njets, _single.label.p, _single.jet_id.p, {_single.P.p, _single.P.p}});
      }
    }
  }

private:
  faktc::Batch8 _lockstep;                            // small events
  faktd::Batch _interleaved;                          // medium ones, and small ones that come alone
  GhostGrid _grid;
  fakt5::Clusterer _single;                           // large ones
};

} // namespace fakt
