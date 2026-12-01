#ifndef __BRUTEFORCECHECK_HH__
#define __BRUTEFORCECHECK_HH__

//----------------------------------------------------------------------
// Written by Claude (Anthropic model Claude Opus 5.5) in November 2026,
// for the FastJet authors; adapted from the brute-force checker
// validation/check_clustering.cc in
// issue-tracker/2026-11-llm-speedups/2026-11-comparisons-round2.
//----------------------------------------------------------------------
//
// clustering_is_correct(cs, why) replays the history of a clustering
// with the pp kt, Cambridge/Aachen or anti-kt algorithm and checks
// that, at every step, the recombination that was carried out has the
// smallest distance (d_ij or d_iB) among the jets present at that
// point. All distances are recomputed with the same arithmetic as the
// library's N^2 strategies, so the comparison is exact (bit for bit).
// Since it only asks for *a* smallest distance, the check does not
// depend on how exactly tied recombinations are ordered, which differs
// between strategies.
//
// It also checks that the history is consistent (each jet recombined
// once, new jets the sums of their parents, recorded d_ij equal to the
// recomputed one).
//
// The cost is O(N^3), fine for events of up to a few hundred particles.

#include "fastjet/ClusterSequence.hh"
#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

inline bool clustering_is_correct(const fastjet::ClusterSequence & cs,
                                  std::string & why) {
  using namespace fastjet;
  typedef ClusterSequence::history_element HE;
  const std::vector<HE> & hist = cs.history();
  const std::vector<PseudoJet> & jets = cs.jets();
  const int n = cs.n_particles();
  const double R2 = cs.jet_def().R() * cs.jet_def().R(), invR2 = 1.0 / R2;

  // rapidity, azimuth and "kt2" (kt^2p) of every jet that ever existed
  std::vector<double> rap(jets.size()), phi(jets.size()), kt2(jets.size());
  for (unsigned i = 0; i < jets.size(); i++) {
    rap[i] = jets[i].rap();
    phi[i] = jets[i].phi_02pi();
    kt2[i] = cs.jet_scale_for_algorithm(jets[i]);
  }
  // the distances, written as in ClusterSequence::_bj_dist & co.
  auto dij = [&](int i, int j) {
    double dphi = std::abs(phi[i] - phi[j]);
    double deta = rap[i] - rap[j];
    if (dphi > pi) dphi = twopi - dphi;
    double k = (kt2[j] < kt2[i]) ? kt2[j] : kt2[i];
    return ((dphi*dphi + deta*deta) * k) * invR2;
  };
  auto diB = [&](int i) {return (R2 * kt2[i]) * invR2;};

  std::ostringstream msg; msg.precision(17);
  if (int(hist.size()) != 2*n) {why = "history does not have 2N entries"; return false;}

  // jets-indices of the jets present at the current step
  std::vector<int> present(n);
  for (int i = 0; i < n; i++) present[i] = i;
  auto remove = [&](int i) {
    std::vector<int>::iterator it = std::find(present.begin(), present.end(), i);
    if (it == present.end()) return false;
    present.erase(it); return true;
  };

  for (int h = n; h < 2*n; h++) {
    const HE & el = hist[h];
    msg.str(""); msg << "step " << h-n << ": ";

    // smallest distance among the jets present
    double dmin = std::numeric_limits<double>::infinity();
    for (unsigned a = 0; a < present.size(); a++) {
      dmin = std::min(dmin, diB(present[a]));
      for (unsigned b = a+1; b < present.size(); b++)
        dmin = std::min(dmin, dij(present[a], present[b]));
    }

    // the recombination that was carried out
    if (el.parent1 < 0 || el.parent1 >= h) {why = msg.str() + "bad parent1"; return false;}
    int i = hist[el.parent1].jetp_index;
    if (!remove(i)) {why = msg.str() + "jet recombined twice"; return false;}
    double d;
    if (el.parent2 == ClusterSequence::BeamJet) {
      d = diB(i);
    } else {
      if (el.parent2 < 0 || el.parent2 >= h) {why = msg.str() + "bad parent2"; return false;}
      int j = hist[el.parent2].jetp_index, k = el.jetp_index;
      if (!remove(j)) {why = msg.str() + "jet recombined twice"; return false;}
      if (k < n || k >= int(jets.size())) {why = msg.str() + "bad index of new jet"; return false;}
      const PseudoJet & a = jets[i], & b = jets[j], & c = jets[k];
      if (c.px() != a.px()+b.px() || c.py() != a.py()+b.py() ||
          c.pz() != a.pz()+b.pz() || c.E()  != a.E()+b.E()) {
        why = msg.str() + "new jet is not the sum of its parents"; return false;
      }
      d = dij(i, j);
      present.push_back(k);
    }
    // (written so as to catch NaNs too)
    if (!(d == dmin)) {
      msg << "recombination at distance " << d << ", smallest available " << dmin;
      why = msg.str(); return false;
    }
    if (!(el.dij == d)) {
      msg << "recorded d_ij " << el.dij << " differs from recomputed " << d;
      why = msg.str(); return false;
    }
  }
  if (!present.empty()) {why = "jets left over at the end"; return false;}
  return true;
}

// clusters the event and checks the result as above; a fastjet::Error
// thrown by the clustering also counts as a failure
inline bool cluster_and_check(const std::vector<fastjet::PseudoJet> & event,
                              const fastjet::JetDefinition & jd, std::string & why) {
  try {
    fastjet::ClusterSequence cs(event, jd);
    return clustering_is_correct(cs, why);
  } catch (const fastjet::Error & e) {
    why = "fastjet::Error: " + e.message();
    return false;
  }
}

// a description of a jet definition for test messages, including the
// strategy (which JetDefinition::description() leaves out), e.g.
// "Longitudinally invariant anti-kt algorithm with R = 0.4, N2MHTLazy9"
inline std::string description_with_strategy(const fastjet::JetDefinition & jd) {
  return jd.description_no_recombiner() + ", "
       + fastjet::ClusterSequence().strategy_string(jd.strategy());
}

#endif // __BRUTEFORCECHECK_HH__
