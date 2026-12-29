#ifndef FASTAKT_ANTIKTPLUGIN_HH
#define FASTAKT_ANTIKTPLUGIN_HH

#include "fastjet/ClusterSequence.hh"
#include "fastjet/JetDefinition.hh"
#include "fastjet/PseudoJet.hh"
#include <string>
#include <vector>

namespace fastakt {

/// anti-kt with the fastakt engine, as a regular FastJet plugin:
///
///   fastakt::AntiKtPlugin plugin(0.4);
///   fastjet::JetDefinition jet_def(&plugin);
///   fastjet::ClusterSequence cs(particles, jet_def);
///   std::vector<fastjet::PseudoJet> jets = sorted_by_pt(cs.inclusive_jets(ptmin));
///
/// The ClusterSequence holds the same history as with antikt_algorithm, so
/// constituents, areas, etc. work as usual.
///
/// - Distances come from FastJet's own rapidities, azimuths and pt^2, so the
///   history is the same bit for bit. Only recombinations with exactly equal
///   distances can come in another order, as between FastJet's strategies.
/// - Recombination schemes other than the E-scheme, and events with infinite,
///   NaN or > 1e140 momenta, are passed on to FastJet's own clustering.
/// - Can be shared between threads. Each thread keeps its work space until it
///   ends. As for any plugin, it must outlive the JetDefinitions that use it.
class AntiKtPlugin : public fastjet::JetDefinition::Plugin {
public:
  explicit AntiKtPlugin(double R);

  std::string description() const override;
  void run_clustering(fastjet::ClusterSequence & cs) const override;
  double R() const override {return _R;}

private:
  double _R;
};

/// the jets of one event, for cluster_events()
struct EventJets {
  /// E-scheme jets with pt >= ptmin, hardest first. jet.constituents() returns
  /// the input particles as they were, with user_index and user_info, in input
  /// order. The jets carry these particles along: they stay valid on their own.
  /// There is no ClusterSequence behind them, so no substructure or areas.
  std::vector<fastjet::PseudoJet> jets;
  /// for each input particle the index of its jet in jets, or -1
  std::vector<int> jet_of_particle;
};

/// anti-kt clustering of many independent events. This avoids the cost of a
/// ClusterSequence per event and handles up to eight events at a time.
///
/// Unlike the plugin it computes rapidity and azimuth itself, to ~1 ulp:
/// distances that agree to within rounding may be ordered differently.
std::vector<EventJets> cluster_events(
    const std::vector<std::vector<fastjet::PseudoJet> > & events,
    double R, double ptmin = 0.0, int nthreads = 1);

/// The same, but takes the particles over instead of copying them into the
/// result, which is a good deal faster: cluster_events(std::move(events), R).
std::vector<EventJets> cluster_events(
    std::vector<std::vector<fastjet::PseudoJet> > && events,
    double R, double ptmin = 0.0, int nthreads = 1);

} // namespace fastakt

#endif // FASTAKT_ANTIKTPLUGIN_HH
