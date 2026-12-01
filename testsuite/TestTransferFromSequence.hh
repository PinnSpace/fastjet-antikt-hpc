#ifndef __TESTTRANSFERFROMSEQUENCE_HH__
#define __TESTTRANSFERFROMSEQUENCE_HH__

//----------------------------------------------------------------------
// Written by Claude (Anthropic model Claude Opus 5.5) in November 2026,
// for the FastJet authors; a shorter version of validation/transfer_test.cc
// in issue-tracker/2026-11-llm-speedups/2026-11-comparisons-round2.
//----------------------------------------------------------------------
//
// Test of ClusterSequence::transfer_from_sequence(...), which the copy
// constructor, the assignment operator and ClusterSequenceArea use,
// and of the structure use count that it records, on which
// delete_self_when_unused() relies (the recording was changed in
// November 2026). A wrong count changes no jet, but makes a
// self-deleting ClusterSequence disappear while its jets are still in
// use, or never. (cs_delete_self.cc covers ClusterSequenceArea, but can
// only detect such errors with a memory checker.)
//
// For each way of filling a ClusterSequence through
// transfer_from_sequence, the test checks that
//  - the recorded count equals the use count of the structure shared
//    pointer, i.e. the number of jets held by the sequence plus one;
//  - with k jets held outside, delete_self_when_unused() leaves a use
//    count of k;
//  - the sequence is not deleted while one of those jets exists, and
//    is deleted when the last of them goes.

#include "TestBase.hh"
#include "fastjet/ClusterSequence.hh"
#include "fastjet/ClusterSequenceArea.hh"

class TestTransferFromSequence : public TestBase {
  std::string short_name()  const {return "TestTransferFromSequence";}
  std::string description() const {
    return "transfer_from_sequence and the use count for delete_self_when_unused";}

  // a ClusterSequence (or ClusterSequenceArea) that counts its own
  // destructions and gives access to the two counts
  template<class Base> class Tracked : public Base {
  public:
    Tracked(int & n_deleted) : Base(), _n_deleted(n_deleted) {}
    Tracked(int & n_deleted, const ClusterSequence & cs) : Base(cs), _n_deleted(n_deleted) {}
    Tracked(int & n_deleted, const vector<PseudoJet> & p, const JetDefinition & jd,
            const AreaDefinition & ad) : Base(p, jd, ad), _n_deleted(n_deleted) {}
    virtual ~Tracked() {_n_deleted++;}
    long use_count() const {return this->_structure_shared_ptr.use_count();}
    long recorded()  const {return this->_structure_use_count_after_construction;}
  private:
    int & _n_deleted;
  };

  // an action for transfer_from_sequence (scales the jets by two)
  class Twice : public FunctionOfPseudoJet<PseudoJet> {
  public:
    PseudoJet result(const PseudoJet & jet) const {return 2.0*jet;}
  };

  int _n_deleted;

  // the checks listed above, for a sequence allocated with new (which
  // this function causes to be deleted)
  template<class Base> void check_counts(Tracked<Base> * cs, const string & name) {
    long njets = cs->jets().size();
    verify_equal(cs->recorded(),  cs->use_count(), name + ": recorded count == use count");
    verify_equal(cs->use_count(), njets + 1,       name + ": use count == number of jets + 1");
    int n_deleted_before = _n_deleted;
    {
      vector<PseudoJet> held = cs->inclusive_jets();  // k jets held outside
      long k = held.size();
      verify_equal(k >= 2, true, name + ": at least two jets");
      cs->delete_self_when_unused();
      verify_equal(cs->use_count(), k, name + ": use count == k after delete_self_when_unused()");
      held.resize(1);
      verify_equal(_n_deleted, n_deleted_before, name + ": not deleted while a jet is held");
      verify_equal(held[0].has_valid_cluster_sequence(), true, name + ": remaining jet still valid");
    }
    verify_equal(_n_deleted, n_deleted_before + 1, name + ": deleted when the last jet goes");
  }

  virtual bool run_test() {
    _n_deleted = 0;
    // the 20 hardest particles of the default event, to keep it fast
    vector<PseudoJet> particles = sorted_by_pt(default_event());
    particles.resize(20);
    JetDefinition jd(antikt_algorithm, 0.4);
    ClusterSequence orig(particles, jd);

    // copy constructor
    check_counts(new Tracked<ClusterSequence>(_n_deleted, orig), "copy");

    // assignment to an empty sequence
    Tracked<ClusterSequence> * c2 = new Tracked<ClusterSequence>(_n_deleted);
    c2->ClusterSequence::operator=(orig);
    check_counts(c2, "assignment");

    // assignment to a sequence that already holds a clustering, with
    // one of its old jets held outside (which must become invalid)
    Tracked<ClusterSequence> * c3 = new Tracked<ClusterSequence>(_n_deleted, orig);
    PseudoJet old_jet = c3->inclusive_jets()[0];
    c3->ClusterSequence::operator=(orig);
    verify_equal(old_jet.has_valid_cluster_sequence(), false, "reassignment: old jet invalid");
    check_counts(c3, "reassignment");

    // transfer with an action on the jets
    Twice twice;
    Tracked<ClusterSequence> * c4 = new Tracked<ClusterSequence>(_n_deleted);
    c4->transfer_from_sequence(orig, &twice);
    check_counts(c4, "transfer with an action");

    // ClusterSequenceArea, which transfers the result of the sequence
    // that did the clustering (with and without ghosts)
    GhostedAreaSpec ghosts(3.0, 1, 0.1);
    AreaType types[] = {active_area_explicit_ghosts, voronoi_area};
    for (AreaType t : types) {
      AreaDefinition ad = (t == voronoi_area) ? AreaDefinition(VoronoiAreaSpec())
                                              : AreaDefinition(t, ghosts);
      check_counts(new Tracked<ClusterSequenceArea>(_n_deleted, particles, jd, ad),
                   "ClusterSequenceArea, " + ad.description());
    }

    // the original is unaffected by all this
    verify_equal(long(orig.structure_shared_ptr().use_count()), long(orig.jets().size()) + 1,
                 "use count of the original unchanged");
    return _pass_test;
  }
};

#endif // __TESTTRANSFERFROMSEQUENCE_HH__
