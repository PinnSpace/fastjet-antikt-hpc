#ifndef __TESTLAZYADAPTIVELARGER_HH__
#define __TESTLAZYADAPTIVELARGER_HH__

//----------------------------------------------------------------------
// Written by Claude (Anthropic model Claude Opus 5.5) in November 2026,
// for the FastJet authors, as part of the work documented in
// issue-tracker/2026-11-llm-speedups/2026-11-comparisons-round2.
//----------------------------------------------------------------------
//
// Test of N2LazyAdaptive (and of Best, which chooses it) at large R.
//
// LazyTilingAdaptive::_set_tile_geometry has two regimes. Normally the
// tile size is tied to R, and a search covers a fixed number of tiles
// in each direction. When those tiles would go all the way round in
// phi (R >~ 2, or few particles), the tile size instead follows the
// density of particles alone, the number of rows of tiles in phi is
// odd, and searches may extend over all tiles, limited only by lower
// bounds on the distances. Reclustering with R = 1000 relies on the
// second regime, which the other tests (with R <~ 1) never reach.
//
// The events below (generated, the same everywhere) cover both regimes
// and the transition between them; each clustering is verified with
// the brute-force check of BruteForceCheck.hh.

#include "TestBase.hh"
#include "BruteForceCheck.hh"
#include <cmath>
#include <string>

class TestLazyAdaptiveLargeR : public TestBase {
  std::string short_name()  const {return "TestLazyAdaptiveLargeR";}
  std::string description() const {return "N2LazyAdaptive and Best at large R";}

  virtual bool run_test() {
    Error::set_print_errors(false);  // (restored at the end)
    _quiet_OK = true;

    const double Rs[] = {2.0, 3.0, 6.3, 10.0, 1000.0};
    const int    Ns[] = {3, 12, 40, 150};
    const JetAlgorithm algs[] = {antikt_algorithm, cambridge_algorithm, kt_algorithm};
    const Strategy strategies[] = {N2LazyAdaptive, Best};

    for (int N : Ns) for (int spread = 0; spread < 2; spread++) {
      // particles spread over |y| < 4 and all phi, or collimated (the
      // constituents of a jet)
      vector<PseudoJet> ev = event(N, spread == 0 ? 4.0 : 0.4);
      for (double R : Rs) for (JetAlgorithm alg : algs) for (Strategy s : strategies) {
        JetDefinition jd(alg, R, E_scheme, s);
        std::string why;
        bool ok = cluster_and_check(ev, jd, why);
        // (the full name is only needed, and built, for failures)
        verify_equal(ok, true, ok ? string("large R") :
                     "N=" + to_string(N) + (spread ? " collimated, " : " spread, ")
                     + description_with_strategy(jd) + " [" + why + "]");
      }
    }
    Error::set_print_errors(true);
    return _pass_test;
  }

  // N particles with |y| < ymax around y = 0 and phi within ymax of
  // phi = 1 (all phi for ymax >= pi); pt between e^-1 and e^5. The
  // random numbers come from TestBase's generator, which is portable and
  // starts from fixed seeds, so the events are the same everywhere.
  vector<PseudoJet> event(int N, double ymax) {
    vector<PseudoJet> ev;
    for (int i = 0; i < N; i++) {
      double y   = uniform_random(-ymax, ymax);
      double phi = (ymax >= pi) ? uniform_random(0.0, twopi) : uniform_random(1.0 - ymax, 1.0 + ymax);
      ev.push_back(PtYPhiM(std::exp(uniform_random(-1.0, 5.0)), y, phi));
    }
    return ev;
  }
};

#endif // __TESTLAZYADAPTIVELARGER_HH__
