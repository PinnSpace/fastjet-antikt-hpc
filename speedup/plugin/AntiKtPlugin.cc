#if !defined(__AVX2__) || !defined(__FMA__) || !defined(__BMI__)
#error "fastakt needs AVX2, FMA and BMI: compile with -march=native or -mavx2 -mfma -mbmi"
#endif

#include "fastakt/AntiKtPlugin.hh"
#include "../src/fastakt.hh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <mutex>
#include <numeric>
#include <sstream>
#include <thread>

using fastjet::ClusterSequence;
using fastjet::JetDefinition;
using fastjet::PseudoJet;

namespace fastakt {
namespace {

typedef std::vector<PseudoJet> Particles;

void check_radius(double R) {
  if (!(R > 0.0) || R > JetDefinition::max_allowable_R)
    throw fastjet::Error("fastakt: R must be positive and at most JetDefinition::max_allowable_R");
}

// FastJet's own kt2, rap and phi, bit for bit: they come out of a PseudoJet.
class FastJetKinematics {
public:
  void operator()(__m256d momentum, double & rap, double & phi, double & inverse_kt2) {
    alignas(32) double p[4];
    _mm256_store_pd(p, momentum);
    _jet.reset_momentum(p[0], p[1], p[2], p[3]);
    rap = _jet.rap();
    phi = _jet.phi_02pi();
    inverse_kt2 = fakt5::inverse_kt2(_jet.kt2());
  }
private:
  PseudoJet _jet;
};

// Copies to px,py,pz,E. Returns false if the engine cannot handle the event:
// non-finite or huge momenta (pt^2 would overflow), or E+|pz| <= 0.
bool copy_momenta(const Particles & particles, std::vector<double> & p4) {
  p4.resize(4 * particles.size());
  bool ok = true;
  double * p = p4.data();
  for (const PseudoJet & particle : particles) {
    p[0] = particle.px(); p[1] = particle.py(); p[2] = particle.pz(); p[3] = particle.E();
    const double largest = std::max(std::max(std::fabs(p[0]), std::fabs(p[1])),
                                    std::max(std::fabs(p[2]), std::fabs(p[3])));
    // (px+py is there because std::max can drop a NaN)
    ok &= largest < 1e140 && !std::isnan(p[0] + p[1])
       && (p[3] + std::fabs(p[2]) > 0.0 || largest == 0.0);
    p += 4;
  }
  return ok;
}

// The particles of a ClusterSequence have been through preprocess() already;
// a second time could change the last digits.
class WithoutPreprocessing : public JetDefinition::Recombiner {
public:
  explicit WithoutPreprocessing(const JetDefinition::Recombiner * recombiner) : _recombiner(recombiner) {}
  std::string description() const override {return _recombiner->description();}
  void recombine(const PseudoJet & a, const PseudoJet & b, PseudoJet & ab) const override {
    _recombiner->recombine(a, b, ab);
  }
private:
  const JetDefinition::Recombiner * _recombiner;
};

// FastJet's own clustering, with the recombiner of cs, copied into cs.
void run_native(ClusterSequence & cs, double R) {
  const WithoutPreprocessing recombiner(cs.jet_def().recombiner());
  const JetDefinition native(fastjet::antikt_algorithm, R, &recombiner);
  const int n = cs.jets().size();
  const ClusterSequence reference(cs.jets(), native);
  const std::vector<ClusterSequence::history_element> & history = reference.history();
  for (size_t i = n; i < history.size(); i++) {
    const int a = history[history[i].parent1].jetp_index;
    if (history[i].parent2 == ClusterSequence::BeamJet) {
      cs.plugin_record_iB_recombination(a, history[i].dij);
    } else {
      int k;
      // take over the merged jet: a+b and b+a can differ in the last digit
      cs.plugin_record_ij_recombination(a, history[history[i].parent2].jetp_index, history[i].dij,
                                        reference.jets()[history[i].jetp_index], k);
    }
  }
}

// Shared by the jets of one event from cluster_events(): gives them their
// constituents. The cluster_hist_index of a jet is its number.
class EventStructure : public fastjet::PseudoJetStructureBase {
public:
  EventStructure(Particles && particles, const std::vector<int> & jet_of_particle, size_t njets)
    : _particles(std::move(particles)), _njets(njets), _index(njets + 1 + _particles.size(), 0) {
    // counting sort; from the back, _index[j] moves from the end of jet j to its beginning
    for (int j : jet_of_particle) if (j >= 0) _index[j]++;
    int end = njets + 1;
    for (size_t j = 0; j <= njets; j++) end = _index[j] += end;
    for (size_t i = jet_of_particle.size(); i-- > 0; )
      if (jet_of_particle[i] >= 0) _index[--_index[jet_of_particle[i]]] = i;
  }
  std::string description() const override {return "jet from fastakt::cluster_events";}
  bool has_constituents() const override {return true;}
  Particles constituents(const PseudoJet & jet) const override {
    const size_t j = jet.cluster_hist_index();
    if (j >= _njets) throw fastjet::Error("fastakt: not a jet from cluster_events");
    Particles out;
    out.reserve(_index[j + 1] - _index[j]);
    for (int m = _index[j]; m < _index[j + 1]; m++) out.push_back(_particles[_index[m]]);
    return out;
  }
private:
  const Particles _particles;
  const size_t _njets;
  std::vector<int> _index;   // jet j has the particles _index[m], _index[j] <= m < _index[j+1]
};

void add_constituents(EventJets & out, Particles && particles) {
  if (out.jets.empty()) return;
  const fastjet::SharedPtr<fastjet::PseudoJetStructureBase> structure(
    new EventStructure(std::move(particles), out.jet_of_particle, out.jets.size()));
  for (size_t j = 0; j < out.jets.size(); j++) {
    out.jets[j].set_cluster_hist_index(j);
    out.jets[j].set_structure_shared_ptr(structure);
  }
}

// Jets above ptmin, hardest first, from the final jets of an engine.
void fill(EventJets & out, Particles && particles, const fakt::Result & result, double ptmin) {
  thread_local std::vector<std::pair<double, int> > order; // -kt2, jet number
  thread_local std::vector<int> rank;
  order.clear();
  for (int j = 0; j < result.njets; j++) {
    const double * p = result.jet(j);
    const double kt2 = p[0]*p[0] + p[1]*p[1];
    if (ptmin <= 0.0 || kt2 >= ptmin*ptmin) order.push_back(std::make_pair(-kt2, j));
  }
  std::sort(order.begin(), order.end());
  rank.assign(result.njets, -1);
  out.jets.reserve(order.size());
  for (size_t r = 0; r < order.size(); r++) {
    const double * p = result.jet(order[r].second);
    rank[order[r].second] = r;
    out.jets.push_back(PseudoJet(p[0], p[1], p[2], p[3]));
  }
  out.jet_of_particle.resize(result.n);
  for (int i = 0; i < result.n; i++) out.jet_of_particle[i] = rank[result.label[i]];
  add_constituents(out, std::move(particles));
}

void fill_native(EventJets & out, Particles && particles, double R, double ptmin) {
  const ClusterSequence cs(particles, JetDefinition(fastjet::antikt_algorithm, R));
  const Particles jets = sorted_by_pt(cs.inclusive_jets(ptmin));
  out.jet_of_particle = cs.particle_jet_indices(jets);
  for (const PseudoJet & jet : jets)
    out.jets.push_back(PseudoJet(jet.px(), jet.py(), jet.pz(), jet.E()));
  add_constituents(out, std::move(particles));
}

} // namespace


AntiKtPlugin::AntiKtPlugin(double R_in) : _R(R_in) {check_radius(R_in);}

std::string AntiKtPlugin::description() const {
  std::ostringstream desc;
  desc << "fastakt implementation of the longitudinally invariant anti-kt algorithm with R = " << _R;
  return desc.str();
}

void AntiKtPlugin::run_clustering(ClusterSequence & cs) const {
  thread_local fakt5::ClustererT<FastJetKinematics> engine;
  thread_local std::vector<double> p4, rap_phi_kt2;

  if (cs.jet_def().recombination_scheme() != fastjet::E_scheme || !copy_momenta(cs.jets(), p4)) {
    run_native(cs, _R);
    return;
  }
  const Particles & particles = cs.jets();
  const int n = particles.size();
  rap_phi_kt2.resize(3 * n);
  for (int i = 0; i < n; i++) {
    rap_phi_kt2[i]       = particles[i].rap();
    rap_phi_kt2[n + i]   = particles[i].phi_02pi();
    rap_phi_kt2[2*n + i] = particles[i].kt2();
  }
  engine.run(p4.data(), n, _R, rap_phi_kt2.data());
  // the engine numbers merged jets n, n+1, ... in order of creation, as cs.jets() does
  for (int s = 0; s < engine.nhist(); s++) {
    const fakt5::Merge & step = engine.hist[s];
    int k;
    if (step.b < 0) cs.plugin_record_iB_recombination(step.a, step.dij);
    else            cs.plugin_record_ij_recombination(step.a, step.b, step.dij, k);
  }
}

namespace {

// Hands out the particles of an event for the result: a copy, or the event itself.
Particles take(const Particles & particles) {return particles;}
Particles take(Particles & particles) {return std::move(particles);}

// Keep capacity between calls on the same worker, never the event results.
// Both overloads share the same scratch buffers.
struct Workspace {
  fakt::Engine engine;
  std::vector<double> p4[8];
};
Workspace & workspace() {
  thread_local Workspace buffers;
  return buffers;
}

template<class Events> std::vector<EventJets> cluster(Events & events, double R, double ptmin, int nthreads) {
  check_radius(R);
  std::vector<EventJets> out(events.size());

  // Work units: up to eight events of similar size, or a single large one.
  std::vector<int> order(events.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(),
                   [&](int a, int b) {return events[a].size() < events[b].size();});
  std::vector<std::pair<size_t, size_t> > units;
  const bool short_batch = nthreads > 1 && events.size() < 4 * size_t(nthreads);
  for (size_t i = 0; i < order.size(); ) {
    size_t end = i + 1;
    while (!short_batch && end < order.size() && end < i + fakt::Engine::group(events[order[end]].size(), R, nthreads)) end++;
    units.push_back(std::make_pair(i, end));
    i = end;
  }

  std::atomic<size_t> next(0);
  std::exception_ptr error;
  std::mutex error_mutex;
  auto work = [&]() {
    try {
      auto & [engine, p4] = workspace();
      for (size_t u; (u = next++) < units.size(); ) {
        const double * p[8];
        int n[8], id[8], lanes = 0;
        for (size_t i = units[u].first; i < units[u].second; i++) {
          auto & particles = events[order[i]];
          if (particles.empty()) continue;
          if (!copy_momenta(particles, p4[lanes])) {
            fill_native(out[order[i]], take(particles), R, ptmin);
            continue;
          }
          p[lanes] = p4[lanes].data(); n[lanes] = particles.size(); id[lanes++] = order[i];
        }
        engine.run(p, n, lanes, R, [&](int l, const fakt::Result & result) {
          fill(out[id[l]], take(events[id[l]]), result, ptmin);
        });
      }
    } catch (...) {
      std::lock_guard<std::mutex> lock(error_mutex);
      if (!error) error = std::current_exception();
      next = units.size();
    }
  };

#ifdef _OPENMP
  // The calling thread is part of the team. The runtime reuses workers
  // across batches, so even a short batch need not start seven threads.
  const int workers = nthreads > 1 ? std::min<size_t>(nthreads, units.size()) : 1;
  if (workers > 1) {
    #pragma omp parallel num_threads(workers)
    { work(); }
  } else if (!units.empty()) {
    work();
  }
#else
  std::vector<std::thread> threads;
  for (int t = 1; t < nthreads && size_t(t) < units.size(); t++) threads.push_back(std::thread(work));
  work();
  for (std::thread & t : threads) t.join();
#endif
  if (error) std::rethrow_exception(error);
  return out;
}

} // namespace

std::vector<EventJets> cluster_events(const std::vector<Particles> & events,
                                      double R, double ptmin, int nthreads) {
  return cluster(events, R, ptmin, nthreads);
}

std::vector<EventJets> cluster_events(std::vector<Particles> && events,
                                      double R, double ptmin, int nthreads) {
  return cluster(events, R, ptmin, nthreads);
}

} // namespace fastakt
