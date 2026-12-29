// TEST ONLY. LD_PRELOAD library that runs every E-scheme antikt_algorithm
// clustering, whatever the strategy, through fastakt::AntiKtPlugin. With it
// FastJet's own, unmodified test programs exercise the fastakt engine.
// The number of clusterings redirected is appended to $FASTAKT_SHIM_LOG.
#include "../fastakt/AntiKtPlugin.hh"
#include <dlfcn.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>

namespace {
std::atomic<long> redirected(0);
thread_local bool inside = false; // the plugin may itself fall back on antikt_algorithm
struct Report {
  ~Report() {
    const char * name = std::getenv("FASTAKT_SHIM_LOG");
    if (!name) return;
    if (FILE * f = std::fopen(name, "a")) {std::fprintf(f, "%ld\n", redirected.load()); std::fclose(f);}
  }
} report;
struct Inside {Inside() {inside = true;} ~Inside() {inside = false;}};
}

namespace fastjet {
// takes the place of the member function in libfastjet
void ClusterSequence::_initialise_and_run_no_decant() {
  if (!inside && _jet_algorithm == antikt_algorithm && !_jets.empty()
      && _jet_def.recombination_scheme() == E_scheme) {
    Inside guard;
    _fill_initial_history();
    _plugin_activated = true;
    fastakt::AntiKtPlugin(_Rparam).run_clustering(*this);
    _plugin_activated = false;
    _update_structure_use_count();
    redirected++;
    return;
  }
  typedef void (*Original)(ClusterSequence *);
  static const Original original = reinterpret_cast<Original>(
    dlsym(RTLD_NEXT, "_ZN7fastjet15ClusterSequence29_initialise_and_run_no_decantEv"));
  if (!original) {std::fprintf(stderr, "shim: original not found\n"); std::abort();}
  original(this);
}
}
