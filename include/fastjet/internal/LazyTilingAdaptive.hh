#ifndef __FASTJET_LAZYTILINGADAPTIVE_HH__
#define __FASTJET_LAZYTILINGADAPTIVE_HH__

//FJSTARTHEADER
// $Id$
//
// Copyright (c) 2005-2026, Matteo Cacciari, Gavin P. Salam and Gregory Soyez
//
//----------------------------------------------------------------------
// This file is part of FastJet.
//
//  FastJet is free software; you can redistribute it and/or modify
//  it under the terms of the GNU General Public License as published by
//  the Free Software Foundation; either version 2 of the License, or
//  (at your option) any later version.
//
//  The algorithms that underlie FastJet have required considerable
//  development. They are described in the original FastJet paper,
//  hep-ph/0512210 and in the manual, arXiv:1111.6097. If you use
//  FastJet as part of work towards a scientific publication, please
//  quote the version you use and include a citation to the manual and
//  optionally also to hep-ph/0512210.
//
//  FastJet is distributed in the hope that it will be useful,
//  but WITHOUT ANY WARRANTY; without even the implied warranty of
//  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
//  GNU General Public License for more details.
//
//  You should have received a copy of the GNU General Public License
//  along with FastJet. If not, see <http://www.gnu.org/licenses/>.
//----------------------------------------------------------------------
//FJENDHEADER

#include <vector>
#include "fastjet/ClusterSequence.hh"

FASTJET_BEGIN_NAMESPACE      // defined in fastjet/internal/base.hh

//----------------------------------------------------------------------
/// \if internal_doc
/// @ingroup internal
/// \class LazyTilingAdaptive
///
/// Tiled N^2-type clustering for the pp generalised-kt family
/// (strategy N2LazyAdaptive). It differs from the other tiled
/// strategies in the following ways:
///
///  - the tile size adapts to the particle density (rather than being
///    tied to R), and is revised as the number of jets goes down, so
///    that tiles hold a few jets each at any stage of the clustering;
///
///  - the positions of the jets are stored contiguously, tile after
///    tile and column after column. A search over a set of adjacent tiles in
///    a column is then a single tight loop over adjacent memory, rather
///    than a walk along several linked lists;
///
///  - columns of tiles, and tiles within the columns, are examined
///    "lazily", i.e. only if a cheap lower bound on the distance to
///    them says that they could hold something relevant;
///
///  - nearest-neighbour (NN) information is repaired "on demand":
///    when a jet disappears, the jets that had it as their NN are
///    not searched for a new NN straight away. Their stored NN
///    distance remains a valid lower bound on the true one, and a
///    new search is carried out only if and when such a jet comes up
///    as the candidate for the next recombination. For this to work
///    the quantity that is minimised is the "directed" distance
///
///        d_i = kt2_i * min(R^2, min_j DeltaR_ij^2)
///
///    (kt2_i being the jet's scale for the algorithm, e.g. 1/pt_i^2
///    for anti-kt), rather than the usual min(kt2_i, kt2_NN) * ...,
///    which would not be a lower bound once the NN has gone. The
///    smallest of the d_i is always equal to the smallest of all the
///    d_ij and d_iB, so the recombination sequence is unaffected;
///
///  - the smallest d_i is tracked with a hierarchy of minima over a
///    plain table of the d_i (minima of groups of 16 entries, of
///    groups of 16 such minima, etc.).
///
/// When several d_i are exactly equal (and minimal), the jet that
/// contains the earliest of the input particles is taken first. In
/// the absence of such exact degeneracies the sequence of
/// recombinations, and the d_ij values, are identical to those of the
/// other N2 strategies.
///
/// The tiling and its contiguous storage come from the
/// 2026-11-fable52-speedup study and the on-demand repair of NN
/// information with directed distances from the N2LazyNN strategy of
/// the 2026-11-gpt-6-astra-speedup study; see
/// issue-tracker/2026-11-llm-speedups/2026-11-comparisons-round2/ for
/// a description, validation and timings.
/// \endif
class LazyTilingAdaptive {
public:
  LazyTilingAdaptive(ClusterSequence & cs);

  /// runs the clustering
  void run();

  /// the largest number of rows of tiles, on either side of a
  /// point, that a search can extend over (and, when the tile size is
  /// tied to R, the largest number of tiles that R can correspond to)
  static const int max_reach = 32;

private:
  // the class that tracks the minimum of the d_i
  class MinFinder;

  //---- tiles and the storage of jets within them ---------------------
  void _set_tile_geometry(int n_jets);
  void _tile_coordinates(double eta, double phi, int & ieta, int & iphi) const;
  void _fill_tiles(int n_jets);
  void _initialise();
  void _rebuild_tiles(int n_jets);
  void _add_to_tile(int slot, int ieta, int iphi,
                    double eta, double phi, double NN_dist);
  void _remove_from_tile(int slot);

  //---- nearest-neighbour (NN) bookkeeping ----------------------------
  void _set_NN(int slot, int NN_slot);
  bool _NN_is_current(int slot) const;
  void _flag_for_update(int slot);
  double _di(int slot) const;

  //---- nearest-neighbour searches ------------------------------------
  struct PhiBounds;
  struct NNSearch;
  struct NewJetScan;
  double _eta_bound(int ieta, double eta, int offset) const;
  double _phi_bound(int iphi, double phi, int offset) const;
  void _raise_max_NN_dist(int ieta, int itile, double NN_dist);
  template<class Scan> void _scan_rows(int column, int row_lo,
                                       int row_hi, Scan & scan) const;
  void _search_NN(int slot);
  void _scan_for_new_jet(int slot, int ieta, int iphi, double eta, double phi,
                         double & best, int & best_slot);
  void _new_jet_is_NN_of(int entry, double dist, int new_jet_slot);

  //---- data ----------------------------------------------------------
  ClusterSequence & _cs;
  const std::vector<PseudoJet> & _jets;
  double _R2, _invR2;

  // Tiling geometry.
  //
  // _tiling_eta_min/max is the rapidity range over which we aim to
  // have tiles of regular size (the first and last columns of tiles
  // extend out to infinity)
  double _tiling_eta_min, _tiling_eta_max;
  // _reach_eta (_reach_phi) is the number of columns (rows) on either
  // side of a point over which a search may need to extend: either
  // enough of them to cover a distance R, or all those that exist
  // (see _set_tile_geometry). The rows within _reach_phi on either
  // side of a given row are all distinct, 2*_reach_phi+1 <= _n_phi.
  int    _reach_eta, _reach_phi, _n_eta, _n_phi, _n_tiles;
  // _eta_edge[i] is the lower edge of column i (i=0..._n_eta, with
  // -infinity for i=0 and +infinity for i=_n_eta); _phi_edge[i] is
  // the lower edge of row i (i=0..._n_phi, with twopi for i=_n_phi)
  std::vector<double> _eta_edge, _phi_edge;
  double _inv_tile_size_eta, _inv_tile_size_phi;

  // Storage of the jets in the tiles.
  //
  // The tile with coordinates (ieta, iphi) has index ieta*_n_phi+iphi.
  // Tile t owns the entries _tile_start[t] ... _tile_start[t+1]-1 of
  // the _entry_xyz arrays; the first _tile_count[t] of these hold
  // jets, while the remainder are unused ("padding") and have values
  // such that they are ignored in searches.
  //
  // After the last tile comes a small "overflow" area with jets that
  // could not be fitted into their tile, which is always examined in
  // searches. It has room for _overflow_capacity jets, a number that
  // is set each time the tiles are (re)built and that grows slowly
  // with the number of jets (see the comments in the .cc file).
  //
  // The whole structure is rebuilt (with a tile size that is adapted
  // to the number of jets that remain) when the number of jets has
  // dropped sufficiently, or the overflow area is full.
  std::vector<int>    _tile_start, _tile_count;
  // an upper bound on the stored NN distance of any jet in the tile,
  // and of any jet in a whole column of tiles
  std::vector<double> _tile_max_NN_dist, _column_max_NN_dist;
  // For each entry: the jet's rapidity and azimuth, and its stored NN
  // distance. The latter is the squared distance to the jet's NN
  // (_R2 if there is no other jet within R), as long as the NN that
  // was recorded for the jet still exists. If it does not, then the
  // stored distance is a lower bound on the true NN distance.
  std::vector<double> _entry_eta, _entry_phi, _entry_NN_dist;
  std::vector<int>    _entry_slot;
  int _overflow_start, _n_overflow, _overflow_capacity;
  int _rebuild_when_n_reaches;
  // work space for (re)building the tiles
  std::vector<double> _tmp_eta, _tmp_phi, _tmp_NN_dist;
  std::vector<int>    _tmp_slot, _tmp_tile;

  /// information that is accessed jet by jet; the position of a jet
  /// in the _slots vector plays the same role as the position in the
  /// TiledJet array of the other tiled strategies. When two jets are
  /// recombined, the new jet takes the lower of their two slots, so a
  /// jet's slot is the smallest of the input-particle indices of its
  /// constituents.
  struct Slot {
    double kt2;          ///< the jet's scale for the algorithm
    int jets_index;      ///< index in _cs.jets() (-1 once the slot is no longer in use)
    int ieta, iphi;      ///< the coordinates of the tile it belongs to
    int entry;           ///< its position in the _entry_xyz arrays
    int NN;              ///< slot of its nearest neighbour (-1 if none)
    /// the jets_index of the jet that was in the NN slot at the time
    /// the NN was recorded; if the NN slot no longer holds that jet,
    /// then the NN information is out of date (cf. _NN_is_current(...))
    int NN_jets_index;
  };
  std::vector<Slot> _slots;

  // jets whose d_i needs to be passed on to the min-finder
  std::vector<int>    _to_update;
  std::vector<char>   _update_flag;

#ifdef FASTJET_LAZYTILINGADAPTIVE_CHECKS
  void _check_consistency(const char * where) const;
#endif
};

FASTJET_END_NAMESPACE

#endif // __FASTJET_LAZYTILINGADAPTIVE_HH__
