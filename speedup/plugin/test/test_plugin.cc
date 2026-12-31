// Compares AntiKtPlugin and cluster_events() with FastJet's own anti-kt.
// Usage: test_plugin EVENTFILE...   (files written by make_events)
#include "../fastakt/AntiKtPlugin.hh"
#include "../../src/common.hh"
#include "fastjet/ClusterSequenceArea.hh"
#include <cmath>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <thread>

using namespace fastjet;
typedef std::vector<PseudoJet> Particles;
typedef std::vector<ClusterSequence::history_element> History;

static int failures = 0;
static void check(bool ok, const std::string & what) {
  if (!ok) {failures++; std::cout << "FAIL: " << what << std::endl;}
}

static bool same_momentum(const PseudoJet & a, const PseudoJet & b) {
  return a.px() == b.px() && a.py() == b.py() && a.pz() == b.pz() && a.E() == b.E();
}

// identical histories, bit for bit, including all momenta
static bool same_history(const ClusterSequence & a, const ClusterSequence & b) {
  const History & x = a.history(), & y = b.history();
  if (x.size() != y.size() || a.jets().size() != b.jets().size()) return false;
  for (size_t i = 0; i < x.size(); i++)
    if (x[i].parent1 != y[i].parent1 || x[i].parent2 != y[i].parent2 || x[i].child != y[i].child ||
        x[i].jetp_index != y[i].jetp_index || x[i].dij != y[i].dij || x[i].max_dij_so_far != y[i].max_dij_so_far) return false;
  for (size_t i = 0; i < a.jets().size(); i++) if (!same_momentum(a.jets()[i], b.jets()[i])) return false;
  return true;
}

// the same sequence of distances, bit for bit: any difference in the history is
// then a different order among steps with exactly the same distance
static bool same_distances(const ClusterSequence & a, const ClusterSequence & b) {
  const History & x = a.history(), & y = b.history();
  if (x.size() != y.size()) return false;
  for (size_t i = 0; i < x.size(); i++) if (x[i].dij != y[i].dij) return false;
  return true;
}

// the same jets (constituents and momenta), in whatever order
typedef std::map<std::vector<int>, PseudoJet> JetMap;
static JetMap jet_map(const ClusterSequence & cs) {
  JetMap out;
  for (const PseudoJet & jet : cs.inclusive_jets()) {
    std::vector<int> index;
    for (const PseudoJet & c : jet.constituents()) index.push_back(c.user_index());
    std::sort(index.begin(), index.end());
    out[index] = jet;
  }
  return out;
}
static double largest_difference = 0.0;   // of a momentum component, relative to E
static bool same_jets(const JetMap & a, const JetMap & b, bool rounding = false) {
  if (a.size() != b.size()) return false;
  for (JetMap::const_iterator i = a.begin(), j = b.begin(); i != a.end(); ++i, ++j)
    if (i->first != j->first) return false;
    else if (!same_momentum(i->second, j->second)) {
      double difference = 0.0;
      for (int k = 0; k < 4; k++) difference = std::max(difference, std::fabs(i->second[k] - j->second[k]) / j->second.E());
      if (!rounding || !(difference <= 2.2e-16)) return false;
      largest_difference = std::max(largest_difference, difference);
    }
  return true;
}
static bool same_jets(const fastakt::EventJets & e, const ClusterSequence & cs, bool rounding = false) {
  JetMap mine;
  std::vector<std::vector<int> > constituents(e.jets.size());
  for (size_t i = 0; i < e.jet_of_particle.size(); i++)
    if (e.jet_of_particle[i] < 0) return false; else constituents[e.jet_of_particle[i]].push_back(i);
  for (size_t j = 0; j < e.jets.size(); j++) {
    if (j && e.jets[j].kt2() > e.jets[j-1].kt2()) return false;
    mine[constituents[j]] = e.jets[j];
  }
  return same_jets(mine, jet_map(cs), rounding);
}

static void number(Particles & p) {for (size_t i = 0; i < p.size(); i++) p[i].set_user_index(i);}

int main(int argc, char ** argv) {
  std::vector<Particles> all;
  long n_same = 0, n_tied = 0, n_events = 0;
  for (int a = 1; a < argc; a++) {
    Events file;
    if (!file.load(argv[a])) {std::cerr << "cannot read " << argv[a] << std::endl; return 2;}
    const int nev = std::min(file.nev, std::max(20, std::min(400, 200000 / file.n)));
    for (int e = 0; e < nev; e++) {
      Particles particles;
      for (int i = 0; i < file.n; i++) {
        const double * p = file.ev(e) + 4*i;
        particles.push_back(PseudoJet(p[0], p[1], p[2], p[3]));
      }
      number(particles);
      for (double R : {0.2, 0.4, 0.8, 1.2}) {
        const fastakt::AntiKtPlugin plugin(R);
        const ClusterSequence mine(particles, &plugin), ref(particles, JetDefinition(antikt_algorithm, R));
        n_events++;
        if (same_history(mine, ref)) n_same++; else if (same_distances(mine, ref)) n_tied++;
        check(same_jets(jet_map(mine), jet_map(ref)), "jets, " + std::string(argv[a]));
      }
      if (all.size() < 3000 && e < 300) all.push_back(particles);
    }
  }
  std::cout << "plugin: identical history (bit for bit) in " << n_same << " of " << n_events
            << " clusterings, other order of exactly equal distances in " << n_tied << std::endl;
  check(n_events > 0 && n_same + n_tied == n_events, "differing histories");

  // --- batch function, sizes mixed, with awkward events in between
  std::mt19937 rng(1);
  std::uniform_real_distribution<double> u(0, 1);
  all.push_back(Particles());
  all.push_back(Particles(1, PseudoJet(1, 0, 0, 1)));
  number(all.back());
  Particles beam;                                          // zero pt, along the beam
  for (int i = 0; i < 20; i++) beam.push_back(PseudoJet(0, 0, i % 2 ? 5 + i : -5 - i, 5 + i));
  for (int i = 0; i < 20; i++) beam.push_back(PtYPhiM(1 + u(rng), 4*u(rng) - 2, 6*u(rng)));
  number(beam);
  all.push_back(beam);
  std::shuffle(all.begin(), all.end(), rng);
  for (double R : {0.4, 0.8, 2.0}) for (int threads : {1, 8}) {
    const std::vector<fastakt::EventJets> jets = fastakt::cluster_events(all, R, 0.0, threads);
    long bad = 0;
    for (size_t e = 0; e < all.size(); e++)
      bad += !same_jets(jets[e], ClusterSequence(all[e], JetDefinition(antikt_algorithm, R)));
    check(bad == 0, "cluster_events: " + std::to_string(bad) + " events differ, R = " + std::to_string(R));
    std::cout << "cluster_events: " << all.size() << " events, R = " << R << ", " << threads << " threads: " << bad << " differ" << std::endl;
  }
  // Exercise both sides of the short-batch cutoff and reuse worker buffers
  // with different event sizes. Earlier results must survive later calls.
  for (size_t count : {1, 8, 16, 31, 32, 33}) {
    if (count > all.size()) continue;
    std::vector<Particles> batch(all.begin(), all.begin()+count);
    const auto first = fastakt::cluster_events(batch, 0.4, 0, 8);
    std::reverse(batch.begin(), batch.end());
    const auto second = fastakt::cluster_events(std::move(batch), 0.8, 0, 8);
    for (size_t i=0; i<count; ++i) {
      check(same_jets(first[i], ClusterSequence(all[i], JetDefinition(antikt_algorithm, 0.4))),
            "short batch, copied input");
      check(same_jets(second[count-1-i], ClusterSequence(all[i], JetDefinition(antikt_algorithm, 0.8))),
            "short batch, moved input");
    }
  }
  for (bool move : {false, true}) { // constituents: the particles that went in, also after everything else is gone
    struct Tag : public PseudoJet::UserInfoBase {explicit Tag(int i_in) : i(i_in) {} int i;};
    std::vector<Particles> events(all.begin(), all.begin() + 60);
    for (Particles & p : events) for (size_t i = 0; i < p.size(); i++) {
      p[i].set_user_index(1000 + 7*i);
      p[i].set_user_info(new Tag(i));
    }
    const std::vector<Particles> in(events);
    std::vector<fastakt::EventJets> jets = move ? fastakt::cluster_events(std::move(events), 0.4, 1.0)
                                                : fastakt::cluster_events(events, 0.4, 1.0);
    events.clear();
    bool ok = true;
    for (size_t e = 0; e < in.size(); e++) {
      const ClusterSequence cs(in[e], JetDefinition(antikt_algorithm, 0.4));
      const Particles ref = sorted_by_pt(cs.inclusive_jets(1.0)), mine(jets[e].jets);
      const std::vector<int> index = jets[e].jet_of_particle;
      jets[e] = fastakt::EventJets();
      ok &= mine.size() == ref.size();
      for (size_t j = 0; ok && j < ref.size(); j++) {
        std::map<int, PseudoJet> a, b;
        for (const PseudoJet & c : mine[j].constituents()) a[c.user_index()] = c;
        for (const PseudoJet & c : ref[j].constituents()) b[c.user_index()] = c;
        ok &= mine[j].has_constituents() && a.size() == mine[j].constituents().size() && a.size() == b.size();
        for (std::map<int, PseudoJet>::const_iterator x = a.begin(), y = b.begin(); ok && x != a.end(); ++x, ++y) {
          const int i = x->second.user_info<Tag>().i;
          ok &= x->first == y->first && x->first == 1000 + 7*i && same_momentum(x->second, y->second) && index[i] == int(j);
        }
      }
    }
    check(ok, "constituents of cluster_events");
    std::cout << "cluster_events: constituents, user_index and user_info " << (ok ? "kept" : "LOST") << std::endl;
  }
  // sizes around the limits between the engines, awkward shapes. With particles 1e-13 apart distances agree to within
  // rounding, so the order of the sums, and with it the last digit of a momentum, may differ; the constituents may not
  for (int size : {1, 2, 3, 7, 8, 40, 299, 300, 301, 900}) for (int kind = 0; kind < 4; kind++) {
    std::vector<Particles> events(9);
    for (Particles & p : events) {
      for (int i = 0; i < size; i++) {
        const double sign = i % 2 ? 1 : -1, tiny = std::pow(10.0, -double(rng() % 12));
        const double pt = 1 + u(rng), y = 8*u(rng) - 4;
        if (kind == 0) p.push_back(PtYPhiM(pt, y, twopi*u(rng)));
        if (kind == 1) p.push_back(PtYPhiM(pt, y, pi + sign*tiny*u(rng)));         // phi = +-pi
        if (kind == 2) p.push_back(PtYPhiM(pt, y, twopi + sign*tiny*u(rng)));      // phi = 0
        if (kind == 3) p.push_back(i % 3 ? PtYPhiM(1e-3*pt, p[i-1].rap() + 0.01*tiny*u(rng), p[i-1].phi() + 0.01*tiny*u(rng))
                                         : PtYPhiM(50*pt, y, twopi*u(rng)));       // collinear
      }
      number(p);
    }
    for (double R : {0.4, 0.8}) {
      const std::vector<fastakt::EventJets> jets = fastakt::cluster_events(events, R);
      for (size_t e = 0; e < events.size(); e++)
        check(same_jets(jets[e], ClusterSequence(events[e], JetDefinition(antikt_algorithm, R)), kind == 3),
              "cluster_events, shape " + std::to_string(kind) + ", " + std::to_string(size) + " particles");
    }
  }
  std::cout << "cluster_events: largest relative momentum difference, particles 1e-13 apart: " << largest_difference << std::endl;
  { // ptmin
    const std::vector<fastakt::EventJets> jets = fastakt::cluster_events(all, 0.4, 5.0);
    bool ok = true;
    for (size_t e = 0; e < all.size(); e++) {
      const ClusterSequence cs(all[e], JetDefinition(antikt_algorithm, 0.4));
      const Particles ref = sorted_by_pt(cs.inclusive_jets(5.0));
      ok &= ref.size() == jets[e].jets.size();
      for (size_t j = 0; ok && j < ref.size(); j++) ok &= same_momentum(ref[j], jets[e].jets[j]);
      const std::vector<int> index = cs.particle_jet_indices(ref);
      ok &= index == jets[e].jet_of_particle;
    }
    check(ok, "cluster_events with ptmin");
  }

  // --- the rest of the ClusterSequence interface
  const Particles & event = *std::find_if(all.begin(), all.end(), [](const Particles & p) {return p.size() == 200;});
  const fastakt::AntiKtPlugin plugin(0.4);
  const JetDefinition mine(&plugin), ref(antikt_algorithm, 0.4);
  {
    const ClusterSequence a(event, mine), b(event, ref);
    check(a.exclusive_dmerge_max(3) == b.exclusive_dmerge_max(3), "exclusive_dmerge_max");
    check(a.unclustered_particles().empty(), "unclustered particles");
    check(plugin.description().find("0.4") != std::string::npos, "description");
  }
  { // explicit-ghost areas: ~10000 extra particles of pt 1e-100
    const AreaDefinition area(active_area_explicit_ghosts, GhostedAreaSpec(4.0, 1, 0.01, 0.0, 0.0));
    const ClusterSequenceArea a(event, mine, area), b(event, ref, area);
    const Particles x = sorted_by_pt(a.inclusive_jets(1.0)), y = sorted_by_pt(b.inclusive_jets(1.0));
    bool ok = x.size() == y.size() && !x.empty();
    for (size_t j = 0; ok && j < x.size(); j++) ok = same_momentum(x[j], y[j]) && x[j].area() == y[j].area();
    check(ok, "areas with explicit ghosts");
  }
  for (RecombinationScheme scheme : {pt_scheme, WTA_pt_scheme, Et2_scheme}) { // handed over to FastJet
    JetDefinition a(&plugin);
    a.set_recombination_scheme(scheme);
    check(same_history(ClusterSequence(event, a), ClusterSequence(event, JetDefinition(antikt_algorithm, 0.4, scheme))), "recombination scheme");
  }
  { // user-defined recombiner
    JetDefinition::DefaultRecombiner recombiner(WTA_pt_scheme);
    JetDefinition a(&plugin);
    a.set_recombiner(&recombiner);
    check(same_history(ClusterSequence(event, a), ClusterSequence(event, JetDefinition(antikt_algorithm, 0.4, &recombiner))), "external recombiner");
  }
  { // too large for the engine, still fine for FastJet (which itself crashes at 1e200)
    Particles p(event);
    p[17] = PseudoJet(1e150, 1, 2, 1e150);
    check(same_history(ClusterSequence(p, mine), ClusterSequence(p, ref)), "huge momentum");
    check(fastakt::cluster_events(std::vector<Particles>(3, p), 0.4)[1].jets.size()
          == ClusterSequence(p, ref).inclusive_jets().size(), "huge momentum in a batch");
  }
  check(ClusterSequence(Particles(), mine).inclusive_jets().empty(), "empty event");
  for (double R : {0.0, -1.0, std::numeric_limits<double>::quiet_NaN(), 1e4}) {
    bool threw = false;
    try {fastakt::AntiKtPlugin p(R);} catch (const Error &) {threw = true;}
    check(threw, "invalid R accepted");
  }
  { // one plugin, several threads
    std::vector<std::thread> threads;
    std::vector<int> bad(8, 0);
    for (int t = 0; t < 8; t++) threads.push_back(std::thread([&, t]() {
      for (size_t e = t; e < all.size() && e < 800; e++)
        bad[t] += !same_jets(jet_map(ClusterSequence(all[e], mine)), jet_map(ClusterSequence(all[e], ref)));
    }));
    for (std::thread & t : threads) t.join();
    for (int b : bad) check(b == 0, "shared plugin in threads");
  }
  std::cout << (failures ? "FAILED" : "all plugin tests passed") << std::endl;
  return failures ? 1 : 0;
}
