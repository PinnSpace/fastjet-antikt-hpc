#ifndef __TESTTILINGEDGECASES_HH__
#define __TESTTILINGEDGECASES_HH__

//----------------------------------------------------------------------
// Written by Claude (Anthropic model Claude Opus 5.5) in November 2026,
// for the FastJet authors, as part of the work documented in
// issue-tracker/2026-11-llm-speedups/2026-11-comparisons-round2 (see
// the README there, and validation/master_issues.cc for the original
// reproducers).
//----------------------------------------------------------------------
//
// Tests of the tiled strategies on inputs with particles at special
// positions, where the strategies used to go wrong:
//
//  M1  all particles (almost) at the same rapidity, a hair below an
//      integer: TilingExtent gave minrap > maxrap, after which N2Tiled,
//      N2MinHeapTiled and N2PoorTiled could access memory outside the
//      tiles (a crash in FastJet 3.5.3).
//  M2  particles at phi = 0 or 2pi - ulp in the lazy tiled strategies:
//      rounding put them in a tile on the other side of phi = 0, where
//      distances are calculated without periodicity (missed pairs, or
//      an InternalError in N2MHTLazy9Alt).
//  M3  tiles of size exactly R (R/2 for N2MHTLazy25): rounding could put
//      two particles closer than R beyond the block of tiles that is
//      searched (missed pairs, or an InternalError).
//  LB  the lower bounds on the distance to a tile used by the lazy
//      strategies to skip tiles could exceed the true distance by a few
//      ulps (missed pairs when two distances differ by a few ulps).
//
// Each case is clustered with every relevant strategy and the result
// is verified with the brute-force check of BruteForceCheck.hh. The
// events are the smallest ones found that fail without the
// corresponding fix (noted for each). They are followed by a small
// sweep over generated events of the same kind.

#include "TestBase.hh"
#include "BruteForceCheck.hh"
#include "fastjet/internal/TilingExtent.hh"
#include <cmath>
#include <cstdlib>
#include <string>

class TestTilingEdgeCases : public TestBase {
  std::string short_name()  const {return "TestTilingEdgeCases";}
  std::string description() const {
    return "tiled strategies on particles at tile edges and at phi=0 (M1, M2, M3, LB)";}

  // builds an event from rows of {pt, rapidity, phi}; PtYPhiM gives
  // massless particles with exactly that rapidity and azimuth
  template<unsigned N> static vector<PseudoJet> event(const double (&rows)[N][3]) {
    vector<PseudoJet> ev;
    for (unsigned i = 0; i < N; i++) ev.push_back(PtYPhiM(rows[i][0], rows[i][1], rows[i][2]));
    return ev;
  }

  // clusters ev with each of the strategies and registers a failure for
  // each clustering that throws or fails the brute-force check
  void check(const vector<PseudoJet> & ev, JetAlgorithm alg, double R,
             const vector<Strategy> & strategies, const string & label) {
    for (unsigned is = 0; is < strategies.size(); is++) {
      Strategy s = strategies[is];
      // (this strategy is only available for anti-kt)
      if (s == N2MHTLazy9AntiKtSeparateGhosts && alg != antikt_algorithm) continue;
      JetDefinition jd(alg, R, E_scheme, s);
      std::string why;
      bool ok = cluster_and_check(ev, jd, why);
      // (the full name is only needed, and built, for failures)
      verify_equal(ok, true, ok ? label : label + ", " + description_with_strategy(jd) + " [" + why + "]");
    }
  }

  virtual bool run_test() {
    Error::set_print_errors(false);  // (restored at the end)
    _quiet_OK = true;  // (thousands of clusterings: list only the failures)

    // the strategies to test ("all" also has N2Plain, as a reference)
    vector<Strategy> tiled = {N2Tiled, N2MinHeapTiled, N2PoorTiled};
    vector<Strategy> lazy  = {N2MHTLazy9, N2MHTLazy9Alt, N2MHTLazy25,
                              N2MHTLazy9AntiKtSeparateGhosts};
    vector<Strategy> all   = {N2Plain, N2Tiled, N2MinHeapTiled, N2PoorTiled,
                              N2MHTLazy9, N2MHTLazy9Alt, N2MHTLazy25,
                              N2MHTLazy9AntiKtSeparateGhosts, N2LazyAdaptive,
                              Best, BestFJ35};
    const double ulp_below_2pi = std::nextafter(twopi, 0.0);

    //------------------------------------------------------------------
    // M1: one particle, and 60 spread in phi, at y = 1 - 2 ulp. Without
    // the fix TilingExtent returns minrap > maxrap; what the tiled
    // strategies then do is undefined (it crashed with the code of
    // 3.5.3, and need not crash now), so TilingExtent is checked
    // directly as well.
    {
      double y = 0.99999999999999978;
      vector<PseudoJet> ev1 = {PtYPhiM(7.7, y, 2.0)}, ev60;
      for (int i = 0; i < 60; i++) ev60.push_back(PtYPhiM(1.0 + i, y, (i + 0.5) * twopi / 60));
      TilingExtent te1(ev1), te60(ev60);
      verify_equal(te1.minrap()  <= te1.maxrap(),  true, "M1, 1 particle: minrap <= maxrap");
      verify_equal(te60.minrap() <= te60.maxrap(), true, "M1, 60 particles: minrap <= maxrap");
      check(ev1,  antikt_algorithm, 0.1, all, "M1, 1 particle");
      check(ev60, antikt_algorithm, 1.0, all, "M1, 60 particles");
    }

    //------------------------------------------------------------------
    // M2: pairs across phi = 0
    {
      // two particles 0.1 apart across phi=0 (N2MHTLazy9 and 25 failed)
      double e1[][3] = {{4.1, 1.5, ulp_below_2pi}, {4.5, 1.6, 0.0}, {0.36, 2.4, pi}};
      check(event(e1), cambridge_algorithm, 1.0, lazy, "M2, pair across phi=0");

      // the same pair amid 400 other particles (N2MHTLazy9 failed)
      vector<PseudoJet> ev = event(e1); ev.pop_back();
      for (int i = 0; i < 400; i++)
        ev.push_back(PtYPhiM(1.0 + 0.01*i, -3.0 + 6.0*((i*37) % 400)/400.0,
                       1.0 + 4.2*((i*101) % 400)/400.0));
      check(ev, cambridge_algorithm, 1.0, lazy, "M2, pair amid 400 particles");

      // phi just above 0 put in the last tile (N2MHTLazy25 failed)
      double e2[][3] = {{0.22464539743408235, -0.99999999999999978, 9.8813129168249309e-324},
                        {46.754344001504279,  -1.0,                 6.25},
                        {1.8010629861865883,   2.2000000000000006,  1.0000000000000002}};
      check(event(e2), cambridge_algorithm, 0.1, lazy, "M2, phi=1e-323");

      // particles of zero pt (phi = 0) next to one at phi = 2pi - 0.025 (N2MHTLazy25 failed)
      double e3[][3] = {{0.0,                -0.90268644429225819, 0.0},
                        {2.8573259210331878, -0.91794822518887287, 6.2587429253460876},
                        {0.0,                 0.43257193034752545, 0.0}};
      check(event(e3), cambridge_algorithm, 0.1, lazy, "M2, zero-pt particles at phi=0");

      // phi = 2pi - ulp next to phi = 0, with R much smaller than the tiles (N2MHTLazy9 failed)
      double e4[][3] = {{2.1660390309393658, -1.4999999999999996, ulp_below_2pi},
                        {2.7997157457472563, -1.5000000000000004, 0.0},
                        {10.336349431468346, -1.9999999999999998, 2.2000000000000006}};
      check(event(e4), antikt_algorithm, 0.01, lazy, "M2, R=0.01");
    }

    //------------------------------------------------------------------
    // M3: pairs a hair closer than R (or R/2) on rapidity grids
    {
      // particles 1 and 5 are 0.39999999999999997 apart (N2Tiled and N2MinHeapTiled failed)
      double e1[][3] = {{1.5594488813107845, -13.0, 3.0}, {2.8403299783116087, 0.0, 0.0},
                        {28.257789919265193, -6.0, 4.0},  {0.30568343931900915, -2.0, 0.0},
                        {2.9860330044317367, -1.4000000000000006, 2.5999999999999992},
                        {3.5496540540736645, -0.39999999999999997, 0.0}};
      check(event(e1), antikt_algorithm, 0.4, tiled, "M3, 6 particles");

      // 34 particles at multiples of simple fractions, to within a few
      // ulp (N2Tiled ended with an InternalError)
      double e2[][3] = {
        {0.18306095426769969, -2.0000000000000004, 0}, {2.7048990837668136, -2.0000000000000009, 0},
        {2.6941075163997992, -2.4000000000000004, 0}, {1.1117664591274306, -7.6000000000000005, 2.4000000000000004},
        {0.19348185677716603, -10.000000000000004, 2.9999999999999991}, {0.67395019161408154, 1.0000000000000002, 4.0000000000000009},
        {1.8180217172948825, 1.3000000000000005, 3.1415926535897931}, {2.6817719707195935, 1.3000000000000003, 6.2831853071795853},
        {0.430337054409898, 0.99999999999999989, 6.2831853071795853}, {0.95465073388925525, 1.1000000000000001, 4.4000000000000004},
        {31.391005988499252, 1.0000000000000002, 4.0000000000000009}, {0.1525735444176381, 1.3000000000000005, 1.0000000000000004},
        {2.4946700786648877, 1.6000000000000001, 0}, {23.994584006242704, 1.3999999999999997, 1.3999999999999997},
        {2.5222746400599436, 1.2000000000000002, 4.8000000000000007}, {3.138434658111815, 1.8000000000000005, 2.0000000000000009},
        {5.869197163160031, 1.5999999999999996, 5.5999999999999988}, {39.533886777975198, -13, 0},
        {23.176536755036576, 1.5999999999999999, 0.39999999999999997}, {38.926012905665367, -10.000000000000004, 0},
        {42.855092927758697, 1.2000000000000006, 0.80000000000000027}, {1.8449527777469177, -1.9999999999999996, 0},
        {0.15657720877037598, 1.1999999999999997, 4.1999999999999984}, {14.094085753333871, 1.2500000000000004, 3.2500000000000009},
        {3.2901679576416196, 1.7, 1.9999999999999998}, {2.37048182107285, -18.000000000000004, 3.9999999999999996},
        {10.063859482139547, -17.999999999999993, 1.0000000000000004}, {0.6879266171993107, 1.4000000000000006, 2.3000000000000012},
        {0.90674253137161487, 1.2499999999999998, 3.1415926535897931}, {0.14930436424355545, 1.9000000000000001, 0.20000000000000001},
        {3.5508807622617349, 1.2999999999999996, 0.29999999999999993}, {0.31143657048442214, 1.1999999999999997, 3.5999999999999992},
        {0.90844473124707403, 0.99999999999999978, 0}, {11.463869321112108, 1.2500000000000004, 1.7500000000000004}};
      check(event(e2), antikt_algorithm, 0.4, tiled, "M3, 34 particles");

      // the same in the lazy strategies: particles 0 and 2 are a hair
      // less than R apart (N2MHTLazy9 failed) ...
      double e3[][3] = {{0.23601289769315498, -3.6000000000000001, 4.0},
                        {1.258211326585629,  -16.000000000000004, 5.9999999999999991},
                        {41.293236434298947, -4.0,                 4.0},
                        {0.20231604864403305, -18.000000000000004, 2.9999999999999996}};
      check(event(e3), antikt_algorithm, 0.4, lazy, "M3, lazy, 4 particles");
      // ... particles 0 and 1, with tiles of R/2 (N2MHTLazy25 failed) ...
      double e4[][3] = {{36.069651944343846, 3.2000000000000002, 4.0},
                        {1.9910942072284559, 3.5999999999999996, 3.9999999999999996},
                        {0.27631264313177967, -13.999999999999998, 2.0000000000000004},
                        {0.20231604864403305, -18.000000000000004, 2.9999999999999996},
                        {5.2291798863539674, 5.6000000000000005, 2.4000000000000004}};
      check(event(e4), antikt_algorithm, 0.4, lazy, "M3, lazy, 5 particles");
      // ... and particles 1 and 2 with R = 0.1 (N2MHTLazy9Alt failed)
      double e5[][3] = {{0.49691785824782597, -6.9999999999999991, 6.0000000000000009},
                        {0.19038259674822722, -0.60000000000000009, 1.0},
                        {0.23584726148197988, -0.70000000000000007, 1.0}};
      check(event(e5), antikt_algorithm, 0.1, lazy, "M3, lazy, 3 particles");
    }

    //------------------------------------------------------------------
    // LB: lower bounds on the distance to a tile in the lazy strategies
    {
      // particles at phi = 0 and 2pi - ulp, a few ulps apart in
      // rapidity: the pair at distance ~ulp(2pi)^2 was missed (N2MHTLazy9)
      double e1[][3] = {{11.771063033207605,  -1.9999999999999998, 0.0},
                        {0.39175548465113352, -2.0000000000000009, ulp_below_2pi},
                        {8.6292626151130669,  -2.0000000000000004, 0.0},
                        {2.1630153787689941,  -1.9999999999999998, ulp_below_2pi},
                        {0.14663547191999463, -9.8813129168249309e-324, 0.0}};
      check(event(e1), kt_algorithm, 0.2, lazy, "LB, distance ~ulp^2");
      // a grid with distances that differ by a few ulps: 0.010000000000000007
      // was taken instead of 0.010000000000000002 (N2MHTLazy25)
      double e2[][3] = {{2, -0.60000000000000009, 5.2359877559829879}, {2, -0.10000000000000001, 4.7123889803846897},
                        {3, -0.10000000000000001, 5.2359877559829879}, {1, -0.10000000000000001, 5.7595865315812871},
                        {2, 0.0, pi}, {2, 0.10000000000000001, pi}, {1, 0.20000000000000001, pi},
                        {1, 0.30000000000000004, pi}, {1, 0.5, pi}, {1, 0.60000000000000009, pi}};
      check(event(e2), kt_algorithm, 1.0, lazy, "LB, near-tie on a grid");
    }

    //------------------------------------------------------------------
    // the event of the 2015-02-infinite-loop report (TestSpecialEvents
    // only checks that it runs), with a check of the result
    {
      vector<PseudoJet> ev = get_event("special-events/2015-02-infinite-loop-simplified.txt");
      verify_equal(ev.size() > 0, true, "2015-02-infinite-loop event read");
      check(ev, cambridge_algorithm, 0.4, lazy, "2015-02-infinite-loop");
      check(ev, cambridge_algorithm, 0.8, lazy, "2015-02-infinite-loop");
    }

    //------------------------------------------------------------------
    // a sweep over generated events of the same kind: particles on grids
    // in rapidity and phi whose spacings are commensurate with R, moved
    // by up to two ulps, with some at phi = 0, 2pi - ulp and pi
    {
      const double Rs[] = {0.1, 0.2, 0.4, 0.5, 1.0};
      const JetAlgorithm algs[] = {antikt_algorithm, cambridge_algorithm, kt_algorithm};
      for (int iev = 0; iev < n_sweep_events; iev++) {
        vector<PseudoJet> ev = grid_event(10 + random_integer(sweep_max_n - 9));
        for (double R : Rs) for (JetAlgorithm alg : algs)
          check(ev, alg, R, all, "sweep event " + to_string(iev));
      }
    }

    Error::set_print_errors(true);
    return _pass_test;
  }

  // number and maximum size of the events of the sweep: with these
  // values it takes about 0.7 s (Apple-silicon VM, 2026) and, on its
  // own, fails without any one of the fixes M2, M3 and LB (an earlier
  // version, with 20 events of up to 80 particles, missed LB)
  static const int n_sweep_events = 40, sweep_max_n = 100;

  // a random integer from 0 to n-1, from TestBase's generator (which is
  // portable and starts from fixed seeds, so the sweep is the same
  // everywhere)
  int random_integer(int n) {return std::min(int(n * random()), n-1);}

  // an event of n particles on grids (as the "boundary" events of
  // check_clustering.cc)
  vector<PseudoJet> grid_event(int n) {
    static const double steps[] = {0.1, 0.2, 0.25, 0.4, 0.5, 1.0};
    vector<PseudoJet> ev;
    for (int i = 0; i < n; i++) {
      double step = steps[random_integer(6)];
      double y   = step * (random_integer(41) - 20);
      double phi = step * random_integer(int(twopi/step) + 1);
      // move both by -2 ... +2 ulps
      int nudge = random_integer(5) - 2;
      for (int k = 0; k < std::abs(nudge); k++) {
        y   = std::nextafter(y,   nudge > 0 ? 1e9 : -1e9);
        phi = std::nextafter(phi, nudge > 0 ? 1e9 : -1e9);
      }
      double u = random();
      if      (u < 0.1) phi = 0.0;
      else if (u < 0.2) phi = std::nextafter(twopi, 0.0);
      else if (u < 0.3) phi = pi;
      if (phi < 0) phi = 0.0;
      if (phi >= twopi) phi = std::nextafter(twopi, 0.0);
      ev.push_back(PtYPhiM(std::exp(uniform_random(-2.0, 4.0)), y, phi));
    }
    return ev;
  }
};

#endif // __TESTTILINGEDGECASES_HH__
