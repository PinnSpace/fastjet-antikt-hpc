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

#include <cmath>
#include <cassert>
#include <limits>
#include <algorithm>
#include "fastjet/internal/LazyTilingAdaptive.hh"
#include "fastjet/internal/TilingExtent.hh"
#include "fastjet/internal/numconsts.hh"
#ifdef FASTJET_LAZYTILINGADAPTIVE_CHECKS
#include <iostream>
#include <sstream>
#endif

using namespace std;

FASTJET_BEGIN_NAMESPACE      // defined in fastjet/internal/base.hh

// definition of the static const member (needed pre C++17 if odr-used)
const int LazyTilingAdaptive::max_reach;

namespace {

/// the squared rapidity-azimuth distance between a and b, with the
/// same arithmetic as ClusterSequence::_bj_dist(...).
inline double geometric_distance(double eta_a, double phi_a,
                                 double eta_b, double phi_b) {
  double dphi = std::abs(phi_a - phi_b);
  double deta = (eta_a - eta_b);
  // The next line gives exactly the same result as 
  //   if (dphi > pi) {dphi = twopi - dphi;}
  // but without a branch
  dphi = std::min(dphi, twopi - dphi);
  return dphi*dphi + deta*deta;
}

/// Lower bounds on squared distances to tiles get multiplied by this
/// factor before being compared to actual distances between
/// particles. The bounds on deta and dphi are individually safe
/// against rounding errors (see _eta_bound(...)); the factor
/// guards against rounding in the combination dphi^2+deta^2 (which may
/// or may not use a fused multiply-add) and in the case where a tile
/// is almost exactly as far in one direction round the cylinder as in
/// the other.
///
/// Each of these rounding effects is at most a few units of epsilon
/// (the machine epsilon) relative to the squared distance, so a
/// reduction by 4096*epsilon (about 9e-13 for double) covers them with
/// a margin of some three orders of magnitude, while its cost (tiles
/// examined unnecessarily because their bound was reduced) is
/// negligible. Being expressed in terms of epsilon rather than as a
/// fixed number, it remains valid if the code is adapted to another
/// floating-point type (a fixed 1e-12 would, for example, be rounded
/// away entirely in single precision).
const double tile_bound_safety_factor = 1.0 - 4096 * numeric_limits<double>::epsilon();

/// When the tile size is tied to R (see _set_tile_geometry), the
/// searches assume that anything further than _reach_eta columns or
/// _reach_phi rows away from a point is further than R from it.
/// The tile size is given a small relative margin with respect to
/// R/reach so that this remains true even with rounding errors in the
/// positions of the tile edges and in the distances (see
/// tile_size_margin in TilingExtent.hh).
const double tile_size_safety_factor = 1.0 + tile_size_margin;

/// the average number of jets that we aim to have in a tile
const double target_tile_occupancy = 6.0;

/// the tiles get rebuilt when the number of jets has dropped to this
/// fraction of what it was when they were last built...
const double rebuild_fraction = 0.5;
/// ... as long as there were at least this many jets at the time
const int    min_n_for_rebuild = 64;

/// The number of jets that can be held in the overflow area (see the
/// description of the storage in the header) is
///
///   max(min_overflow_capacity, overflow_capacity_per_sqrt_n * sqrt(n))
///
/// where n is the number of jets at the moment that the tiles are
/// (re)built. Up to n = 4096 this is min_overflow_capacity.
///
/// A new jet goes to the overflow area when the tile that it belongs
/// to has no free entry, and it stays there until it is recombined.
/// When the area is full all the tiles have to be rebuilt, which
/// takes a time proportional to n. With the kt and Cambridge/Aachen
/// algorithms a jet can wait a long time for its next recombination,
/// and the number of jets that are in the overflow area at any one
/// time, if it is never allowed to fill, grows in proportion to n (it
/// reached 1.3 10^-3 n in tests with up to 3 10^6 particles). With a
/// fixed capacity the number of rebuilds is then proportional to n
/// and their contribution to the clustering time to n^2: with a
/// capacity of 16, as used until 2026-12, the rebuilds were measured
/// (on one x86-64 machine) to take about 2% of the time for 10^5
/// uniformly distributed particles, 15% for 3 10^5 and nearly half
/// of it for 10^6 (and events with pileup had as many rebuilds at
/// 1.8 10^5 particles as uniform ones at 3 10^5). For anti-kt the
/// area essentially never fills.
///
/// On the other hand every search for neighbours looks at all the
/// jets in the overflow area, which argues against a capacity that is
/// simply proportional to n, and a rebuild also has its benefits: it
/// empties the overflow area and adapts the size of the tiles to the
/// number of jets that remain. Balancing the costs gives a capacity
/// that grows as sqrt(n). The coefficient below was chosen from
/// timings of the kt and Cambridge/Aachen algorithms with 10^5 to
/// 3 10^6 particles (2026-12, on an Apple-silicon machine): values
/// from 0.18 to 0.35 were within 4% of the best, 0.5 was 3-8% slower
/// for 10^6 particles or more and 0.0625 up to 40% slower. With it,
/// for uniformly distributed particles the number of rebuilds caused
/// by a full overflow area is 0-2 up to 3 10^5 particles, 15-17 for
/// 10^6 (instead of 200-240) and 40-50 for 3 10^6 (instead of
/// 630-730), and the clustering of 10^6 (3 10^6) particles takes
/// 50-70% (27-40%) of the time that it took with a capacity of 16.
const int    min_overflow_capacity = 16;
const double overflow_capacity_per_sqrt_n = 0.25;

/// when a search has to examine more than this many adjacent tiles in
/// a column, it goes through them one by one rather than in one go 
/// (cf. _scan_rows)
const int    max_rows_scanned_in_one_go = 4;

/// The smallest of n values, for n a multiple of 8. It is calculated
/// with 8 independent running minima rather than one, so that the
/// processor (or the compiler, through vectorisation) can work on
/// them in parallel: a single running minimum is a chain of n
/// operations, each of which has to wait for the previous one.
template<int n> inline double min_of(const double * v) {
  double m[8];
  for (int k = 0; k < 8; k++) m[k] = v[k];
  for (int i = 8; i < n; i += 8) {
    for (int k = 0; k < 8; k++) m[k] = std::min(m[k], v[i+k]);
  }
  for (int k = 0; k < 4; k++) m[k] = std::min(m[k], m[k+4]);
  return std::min(std::min(m[0], m[1]), std::min(m[2], m[3]));
}

/// the rapidity given to unused entries in the tiles, which ensures
/// that the distance to them is never smaller than any other distance
const double padding_eta = numeric_limits<double>::infinity();

} // anonymous namespace


//======================================================================
//
//         Keeping track of the smallest d_i
//
//======================================================================

//----------------------------------------------------------------------
/// Keeps track of the slot with the smallest d_i. Its interface is:
///
///   MinFinder(di)         constructor from the vector of initial d_i
///                         values, indexed by slot
///   min_slot()            the slot with the smallest d_i
///   min_value()           the corresponding d_i
///   remove(slot)          indicates that the slot is no longer in use
///   update(slot, value)   updates the d_i for the slot
///   refresh()             to be called once the remove and update calls
///                         for a given step have been made, before
///                         asking for the minimum again
///
/// It has a simple, well-defined behaviour when several slots have
/// exactly the same minimal d_i: it returns the lowest of those
/// slots. Since a jet's slot is the smallest of the slots of the two
/// jets that it was made from, this means that among jets with
/// identical d_i the one that is taken first is the one that contains
/// the earliest of the input particles.
///
/// The d_i are held in a table indexed by slot (level 0). Level l+1
/// holds the minimum of each group of "fanout" consecutive entries of
/// level l, and so on up to a top level that is small enough to be
/// scanned directly. After a recombination, the minima are
/// recalculated for the groups that contain a slot that was touched,
/// then for the groups of the next level in which one of those minima
/// changed, etc. The first smallest entry of the table is found by
/// working down from the top, each time taking the first of the
/// entries that have the minimal value. The cost is O(log N) per
/// recombination, in loops over short stretches of contiguous memory.
class LazyTilingAdaptive::MinFinder {
public:
  MinFinder(const vector<double> & di) {
    // Establish the sizes of the levels and where each starts within
    // a single array. Space for a level is a multiple of fanout,
    // with entries that are not in use holding the "unused" value (as
    // do slots once they have been removed).
    _n_slots = di.size();
    int size = _n_slots, total = 0;
    _n_levels = 0;
    while (true) {
      assert(_n_levels < max_levels);
      _start[_n_levels] = total;
      _size [_n_levels] = size;
      _n_levels++;
      total += ((size + fanout - 1) / fanout) * fanout;
      if (size <= max_top_size) break;
      size = (size + fanout - 1) / fanout;
    }
    _value.assign(max(total, int(fanout)), unused());
    copy(di.begin(), di.end(), _value.begin());
    for (int level = 0; level + 1 < _n_levels; level++) {
      for (int group = 0; group < _size[level+1]; group++) {
        _value[_start[level+1] + group] = min_of<fanout>(&_value[_start[level] + group*fanout]);
      }
    }
    // flags: whether a slot is in use, and whether a group of level 0
    // is already in the list of those to be recalculated
    _flags.assign(_n_slots + (_n_slots + fanout - 1) / fanout, 0);
    _in_use   = _flags.empty() ? 0 : &_flags[0];
    _is_stale = _in_use + _n_slots;
    for (int i = 0; i < _n_slots; i++) _in_use[i] = 1;
    _find_minimum();
  }

  int    min_slot()  const {return _min_slot;}
  double min_value() const {return _min_value;}

  void update(int slot, double value) {
    _value[slot] = value;
    int group = slot / fanout;
    if (!_is_stale[group]) {
      _is_stale[group] = 1;
      _stale.push_back(group);
    }
  }

  void remove(int slot) {
    _in_use[slot] = 0;
    update(slot, unused());
  }

  /// brings the minimum up to date; to be called once all the
  /// remove(...) and update(...) calls for a given step have been
  /// made
  void refresh() {
    for (unsigned i = 0; i < _stale.size(); i++) _is_stale[_stale[i]] = 0;
    // _stale holds the groups to be recalculated at the current level
    for (int level = 0; level + 1 < _n_levels; level++) {
      _stale_above.clear();
      for (unsigned i = 0; i < _stale.size(); i++) {
        int group = _stale[i];
        double group_min = min_of<fanout>(&_value[_start[level] + group*fanout]);
        double & stored_min = _value[_start[level+1] + group];
        if (group_min == stored_min) continue;
        stored_min = group_min;
        // the group that this one belongs to in the level above (if
        // that is not the top level) needs recalculating; there are
        // only ever a few of these, so a search through the list is
        // enough to avoid duplicates
        if (level + 2 == _n_levels) continue;
        int group_above = group / fanout;
        if (find(_stale_above.begin(), _stale_above.end(), group_above) == _stale_above.end()) {
          _stale_above.push_back(group_above);
        }
      }
      _stale.swap(_stale_above);
    }
    _stale.clear();
    _find_minimum();
  }

private:
  enum {fanout = 16, max_top_size = 16, 
        max_levels = 9}; // (enough for 16^9 slots)
  static double unused() {return numeric_limits<double>::infinity();}

  void _find_minimum() {
    // the first of the smallest entries of the top level...
    int level = _n_levels - 1;
    const double * v = &_value[_start[level]];
    int index = 0;
    double m = v[0];
    for (int i = 1; i < _size[level]; i++) {
      if (v[i] < m) {m = v[i]; index = i;}
    }
    // ...and then at each level below, the first of the entries of the
    // corresponding group that has that value
    while (level > 0) {
      level--;
      v = &_value[_start[level] + index*fanout];
      int i = 0;
      while (i < fanout-1 && v[i] != m) i++;
      index = index*fanout + i;
    }
    _min_slot  = index;
    _min_value = m;
    // If the smallest d_i is infinite, it cannot be told apart from
    // the entries that are not in use: revert to an explicit search
    // for the first slot that is in use (all of them have that d_i).
    // The same is done if the slot that was found is not in use, which
    // can only happen if some d_i is not a number.
    if (!(m < unused()) || index >= _n_slots || !_in_use[index]) {
      for (int i = 0; i < _n_slots; i++) {
        if (_in_use[i]) {_min_slot = i; _min_value = _value[i]; break;}
      }
    }
  }

  int    _n_slots, _n_levels, _min_slot;
  double _min_value;
  int    _start[max_levels], _size[max_levels];  // where each level starts in _value, and its size
  vector<double> _value;         // the levels, one after the other
  vector<char>   _flags;
  char   * _in_use, * _is_stale;
  vector<int>    _stale, _stale_above;
};


//======================================================================
//
//         Tiles and the storage of jets within them
//
//======================================================================

LazyTilingAdaptive::LazyTilingAdaptive(ClusterSequence & cs) :
  _cs(cs), _jets(cs.jets()) {
  double R = cs.jet_def().R();
  _R2 = R*R;
  _invR2 = 1.0 / _R2;
}

//----------------------------------------------------------------------
/// Decides on the size of the tiles for a situation with n_jets jets
/// and sets up the information about their geometry.
///
/// Columns of tiles (index ieta) are at constant rapidity; the first and
/// last columns extend out to infinite |rapidity|. Rows (index iphi)
/// are at constant azimuth and are periodic.
///
/// The tile size is chosen so that the tiles contain on average
/// roughly target_tile_occupancy jets each. A search around a point
/// examines the tiles within _reach_eta columns and _reach_phi rows
/// of the point's tile (for as long as lower bounds on the distance to
/// them say that this is needed), where the rows on the two sides
/// must all be distinct, 2*_reach_phi+1 <= _n_phi. There are two
/// regimes:
///
/// - normally the tile size is tied to R: it is at least R/reach,
///   with reach an integer, so that anything within R of a point is
///   within reach tiles of it in each direction;
///
/// - when that would have the rows within reach of a point going
///   all the way round in phi (which happens for R >~ 2, and when
///   there are only a few jets), the tile size is instead independent
///   of R and the searches are allowed to extend over all columns and
///   all rows (the number of rows is then odd, so that those on
///   the two sides of a point's row are distinct and together make
///   up all the other rows). Only the lower bounds on distances
///   then limit the searches. Without this, a large R (e.g. the
///   R=1000 that is often used to recluster the constituents of a
///   jet) would lead to a few columns of many narrow rows.
void LazyTilingAdaptive::_set_tile_geometry(int n_jets) {
  double R = sqrt(_R2);

  // the tile size that would give the target occupancy
  double area = max(_tiling_eta_max - _tiling_eta_min, 1.0) * twopi;
  double ideal_size = sqrt(target_tile_occupancy * area / n_jets);

  int reach;
  double tile_size;
  if (ideal_size >= R) {
    // low density of jets: tiles are larger than R, and a search for
    // neighbours within R only ever needs to look one tile away
    reach = 1;
    tile_size = ideal_size;
  } else {
    // high density: tiles are a fraction of R in size
    double ratio = R / ideal_size;
    reach = (ratio < max_reach) ? max(1, int(ratio + 0.5)) : max_reach;
    tile_size = R / reach;
  }
  tile_size = max(tile_size, (R / reach) * tile_size_safety_factor);

  _n_phi = int(floor(twopi/tile_size));
  bool tile_size_tied_to_R = (_n_phi >= 2*reach+1);
  if (tile_size_tied_to_R) {
    _reach_eta = _reach_phi = reach;
  } else {
    // tiles of the ideal size (but no more than 2*max_reach+1
    // rows), and searches that can cover all the tiles
    tile_size = ideal_size;
    _n_phi = min(int(floor(twopi/tile_size)), 2*max_reach+1);
    if (_n_phi % 2 == 0) _n_phi--;
    _n_phi = max(_n_phi, 3);
    _reach_phi = (_n_phi-1)/2;
  }

  // columns
  _n_eta = max(1, int(ceil((_tiling_eta_max - _tiling_eta_min)/tile_size)));
  _inv_tile_size_eta = 1.0/tile_size;
  _eta_edge.resize(_n_eta+1);
  _eta_edge[0]      = -numeric_limits<double>::infinity();
  _eta_edge[_n_eta] =  numeric_limits<double>::infinity();
  for (int i = 1; i < _n_eta; i++) _eta_edge[i] = _tiling_eta_min + i * tile_size;
  if (!tile_size_tied_to_R) _reach_eta = _n_eta - 1;

  // rows (in the normal regime they come out slightly taller than
  // the nominal tile size, since there is a whole number of them)
  double tile_size_phi = twopi / _n_phi;
  _inv_tile_size_phi = 1.0/tile_size_phi;
  _phi_edge.resize(_n_phi+1);
  for (int i = 0; i < _n_phi; i++) _phi_edge[i] = i * tile_size_phi;
  _phi_edge[_n_phi] = twopi;

  _n_tiles = _n_eta * _n_phi;
}


//----------------------------------------------------------------------
/// determines which tile the point eta,phi belongs to. The result is
/// guaranteed to satisfy
///
///   _eta_edge[ieta] <= eta < _eta_edge[ieta+1]
///   _phi_edge[iphi] <= phi < _phi_edge[iphi+1]
///
/// exactly, which is what makes the lower bounds on distances to
/// tiles (in _eta_bound and _phi_bound) safe against rounding errors.
inline void LazyTilingAdaptive::_tile_coordinates(double eta, double phi,
                                                  int & ieta, int & iphi) const {
  if (!(eta >= _eta_edge[1])) {
    ieta = 0;
  } else if (eta >= _eta_edge[_n_eta-1]) {
    ieta = _n_eta-1;
  } else {
    // here _n_eta >= 3 and the result is in the range 1 ... _n_eta-2
    ieta = int((eta - _tiling_eta_min) * _inv_tile_size_eta);
    if (ieta < 1) ieta = 1;
    if (ieta > _n_eta-2) ieta = _n_eta-2;
    // correct for possible rounding
    while (eta <  _eta_edge[ieta])   ieta--;
    while (eta >= _eta_edge[ieta+1]) ieta++;
  }

  // phi is in the range 0 <= phi < 2pi
  if (!(phi > 0)) {
    iphi = 0;
  } else {
    iphi = int(phi * _inv_tile_size_phi);
    if (iphi > _n_phi-1) iphi = _n_phi-1;
    while (iphi > 0        && phi <  _phi_edge[iphi])   iphi--;
    while (iphi < _n_phi-1 && phi >= _phi_edge[iphi+1]) iphi++;
  }
}


//----------------------------------------------------------------------
/// places the n_jets jets whose information is in the _tmp_xyz arrays
/// into the tiles, giving each tile exactly the space that it needs.
void LazyTilingAdaptive::_fill_tiles(int n_jets) {
  _tile_count.assign(_n_tiles, 0);
  _tile_start.resize(_n_tiles+1);
  _tile_max_NN_dist.assign(_n_tiles, 0.0);
  _column_max_NN_dist.assign(_n_eta, 0.0);
  _tmp_tile.resize(n_jets);

  // work out which tile each jet belongs to and how many jets each
  // tile has
  for (int i = 0; i < n_jets; i++) {
    Slot & slot = _slots[_tmp_slot[i]];
    _tile_coordinates(_tmp_eta[i], _tmp_phi[i], slot.ieta, slot.iphi);
    int itile = slot.ieta*_n_phi + slot.iphi;
    _tmp_tile[i] = itile;
    _tile_count[itile]++;
  }
  int start = 0;
  for (int itile = 0; itile < _n_tiles; itile++) {
    _tile_start[itile] = start;
    start += _tile_count[itile];
    _tile_count[itile] = 0;
  }
  _tile_start[_n_tiles] = _overflow_start = n_jets;
  _n_overflow = 0;
  _overflow_capacity = max(min_overflow_capacity,
                           int(overflow_capacity_per_sqrt_n * sqrt(double(n_jets))));

  int size = n_jets + _overflow_capacity;
  _entry_eta.resize(size);
  _entry_phi.resize(size);
  _entry_NN_dist.resize(size);
  _entry_slot.resize(size);

  for (int i = 0; i < n_jets; i++) {
    int itile = _tmp_tile[i];
    int entry = _tile_start[itile] + _tile_count[itile]++;
    _entry_eta[entry]     = _tmp_eta[i];
    _entry_phi[entry]     = _tmp_phi[i];
    _entry_NN_dist[entry] = _tmp_NN_dist[i];
    _entry_slot[entry]    = _tmp_slot[i];
    Slot & slot = _slots[_tmp_slot[i]];
    slot.entry = entry;
    _raise_max_NN_dist(slot.ieta, itile, _tmp_NN_dist[i]);
  }

  _rebuild_when_n_reaches = (n_jets >= min_n_for_rebuild) ? int(n_jets * rebuild_fraction) : 0;
}

//----------------------------------------------------------------------
/// sets up the initial jets, places them in tiles and finds their
/// nearest neighbours
void LazyTilingAdaptive::_initialise() {
  int n = _jets.size();

  // the rapidity range over which we will have tiles of normal size
  TilingExtent extent(_cs);
  _tiling_eta_min = extent.minrap();
  _tiling_eta_max = extent.maxrap();
  // protect against inconsistent or absurd extents (e.g. all particles
  // at very large rapidities)
  if (!(_tiling_eta_max >= _tiling_eta_min) || 
      !(_tiling_eta_max - _tiling_eta_min < 1e4)) _tiling_eta_max = _tiling_eta_min;

  _slots.resize(n);
  _update_flag.assign(n, 0);
  _to_update.reserve(n);
  _tmp_eta.resize(n);
  _tmp_phi.resize(n);
  _tmp_NN_dist.resize(n);
  _tmp_slot.resize(n);
  for (int i = 0; i < n; i++) {
    Slot & slot = _slots[i];
    slot.kt2 = _cs.jet_scale_for_algorithm(_jets[i]);
    slot.jets_index = i;
    slot.NN = slot.NN_jets_index = -1;
    _tmp_eta[i] = _jets[i].rap();
    _tmp_phi[i] = _jets[i].phi_02pi();
    // (the NN distance will be set in the searches below; starting
    // with zero here means that after those searches the tiles'
    // max_NN_dist will be exactly the largest NN distance in the tile)
    _tmp_NN_dist[i] = 0.0;
    _tmp_slot[i] = i;
  }

  _set_tile_geometry(n);
  _fill_tiles(n);

  // now find the nearest neighbours
  for (int i = 0; i < n; i++) _search_NN(i);
}

//----------------------------------------------------------------------
/// redoes the tiling for the n_jets jets that remain
void LazyTilingAdaptive::_rebuild_tiles(int n_jets) {
  int n = 0;
  int end = _overflow_start + _n_overflow;
  for (int entry = 0; entry < end; entry++) {
    // (unused entries have a negative slot)
    if (_entry_slot[entry] < 0) continue;
    _tmp_eta[n]     = _entry_eta[entry];
    _tmp_phi[n]     = _entry_phi[entry];
    _tmp_NN_dist[n] = _entry_NN_dist[entry];
    _tmp_slot[n]    = _entry_slot[entry];
    n++;
  }
  assert(n == n_jets);
  _set_tile_geometry(n_jets);
  _fill_tiles(n_jets);
}

//----------------------------------------------------------------------
/// adds a jet to the tile with coordinates ieta, iphi if that has
/// room, or to the overflow area if not (the clustering loop makes
/// sure that the overflow area always has room).
inline void LazyTilingAdaptive::_add_to_tile(int islot, int ieta, int iphi,
                              double eta, double phi, double NN_dist) {
  int itile = ieta*_n_phi + iphi;
  int entry = _tile_start[itile] + _tile_count[itile];
  if (entry < _tile_start[itile+1]) {
    _tile_count[itile]++;
    _raise_max_NN_dist(ieta, itile, NN_dist);
  } else {
    entry = _overflow_start + _n_overflow++;
  }
  _entry_eta[entry]     = eta;
  _entry_phi[entry]     = phi;
  _entry_NN_dist[entry] = NN_dist;
  _entry_slot[entry]    = islot;
  Slot & slot = _slots[islot];
  slot.ieta  = ieta;
  slot.iphi  = iphi;
  slot.entry = entry;
}

//----------------------------------------------------------------------
/// removes the jet from its tile (or from the overflow area), moving
/// the last of the jets there into the gap
inline void LazyTilingAdaptive::_remove_from_tile(int islot) {
  const Slot & slot = _slots[islot];
  int entry = slot.entry;
  int last;
  if (entry >= _overflow_start) {
    last = _overflow_start + (--_n_overflow);
  } else {
    int itile = slot.ieta*_n_phi + slot.iphi;
    last = _tile_start[itile] + (--_tile_count[itile]);
  }
  if (entry != last) {
    _entry_eta[entry]     = _entry_eta[last];
    _entry_phi[entry]     = _entry_phi[last];
    _entry_NN_dist[entry] = _entry_NN_dist[last];
    _entry_slot[entry]    = _entry_slot[last];
    _slots[_entry_slot[entry]].entry = entry;
  }
  // the entry that has been freed is now padding
  _entry_eta[last]     = padding_eta;
  _entry_NN_dist[last] = 0.0;
  _entry_slot[last]    = -1;
}


//======================================================================
//
//               Nearest-neighbour (NN) bookkeeping
//
//======================================================================

//----------------------------------------------------------------------
/// records that the NN of the jet in islot is the jet in NN_slot (or
/// that it has no NN if NN_slot is -1), together with the identity of
/// that jet
inline void LazyTilingAdaptive::_set_NN(int islot, int NN_slot) {
  Slot & slot = _slots[islot];
  slot.NN = NN_slot;
  slot.NN_jets_index = (NN_slot >= 0) ? _slots[NN_slot].jets_index : -1;
}

//----------------------------------------------------------------------
/// Returns true if the NN information of the jet in islot is up to
/// date, i.e. if the jet that was recorded as its NN still exists (or
/// it was recorded as having no NN within R).
///
/// The recombinations never search afresh for the NN of the jets
/// whose NN has just disappeared. Instead:
///
/// - if the NN information of a jet is up to date, then it is exact:
///   a jet that appears later and is closer than the recorded NN
///   replaces it straight away (cf. _scan_for_new_jet(...));
///
/// - if it is not, the stored NN distance is a lower bound on the
///   true one (the disappearance of jets can only increase a NN
///   distance, and a jet that appears later and is closer than the
///   stored distance again replaces the NN straight away). The d_i
///   that is derived from it is therefore a lower bound on the true
///   d_i, and it is only when such a d_i turns out to be the smallest
///   of all that the true NN needs to be established (cf. run()).
inline bool LazyTilingAdaptive::_NN_is_current(int islot) const {
  const Slot & slot = _slots[islot];
  return slot.NN < 0 || _slots[slot.NN].jets_index == slot.NN_jets_index;
}

//----------------------------------------------------------------------
inline void LazyTilingAdaptive::_flag_for_update(int islot) {
  if (!_update_flag[islot]) {
    _update_flag[islot] = 1;
    _to_update.push_back(islot);
  }
}

//----------------------------------------------------------------------
/// returns the d_i of the jet (multiplied by R^2): the product of the
/// jet's own scale and its stored NN distance. 
///
/// This differs from ClusterSequence::_bj_diJ(...), which uses the
/// smaller of the scales of the jet and of its NN. The smallest of the
/// d_i is nevertheless the same: for the pair of jets i,j with the
/// smallest d_ij = min(kt2_i, kt2_j) DeltaR_ij^2 the jet with the
/// smaller scale, say i, necessarily has j as a NN and so d_i = d_ij,
/// while for any jet d_i >= min(d_iB, min_j d_ij). Unlike the usual
/// form, d_i remains a lower bound on its true value when the jet's
/// NN disappears.
inline double LazyTilingAdaptive::_di(int islot) const {
  const Slot & slot = _slots[islot];
  return _entry_NN_dist[slot.entry] * slot.kt2;
}


//======================================================================
//
//               Nearest-neighbour searches
//
//======================================================================

//----------------------------------------------------------------------
/// makes sure that the upper bounds on the NN distances in a tile (and
/// in the column that it belongs to) are no smaller than NN_dist
inline void LazyTilingAdaptive::_raise_max_NN_dist(int ieta, int itile, 
                                                   double NN_dist) {
  if (NN_dist > _tile_max_NN_dist[itile]) {
    _tile_max_NN_dist[itile] = NN_dist;
    if (NN_dist > _column_max_NN_dist[ieta]) _column_max_NN_dist[ieta] = NN_dist;
  }
}

//----------------------------------------------------------------------
// Lower bounds on the distance from a point to the tiles around it.
//
// In order to decide whether a given tile needs to be examined in a
// search, we use a lower bound on the squared distance between the
// point that we are searching around and any jet in that tile. It is
// the sum of
//
// - the square of the distance in eta from the point to the nearest
//   edge of the tile's column (zero for the point's own column)
// - the square of the distance in phi from the point to the nearest
//   edge of the tile's row (zero for the point's own row)
//
// The edges used are exactly those that determined the assignment of
// jets to tiles in _tile_coordinates(...). Since floating-point
// subtraction is monotonic, this ensures that the |deta| (|dphi|)
// calculated between the point and any jet in that column (row) is
// never smaller than the one calculated to the edge.

//----------------------------------------------------------------------
/// returns the bound for the column that is "offset" columns (!= 0) away
/// from the column ieta that contains the point (infinity if there is no
/// such column)
inline double LazyTilingAdaptive::_eta_bound(int ieta, double eta, 
                                             int offset) const {
  int column = ieta + offset;
  double d;
  if (offset > 0) {
    if (column >= _n_eta) return numeric_limits<double>::infinity();
    d = _eta_edge[column] - eta;
  } else {
    if (column < 0)        return numeric_limits<double>::infinity();
    d = eta - _eta_edge[column+1];
  }
  return d*d*tile_bound_safety_factor;
}

//----------------------------------------------------------------------
/// returns the bound for the row that is "offset" rows (!= 0,
/// and no more than _reach_phi) away from the row iphi that contains
/// the point, taking into account the periodicity in phi (the two
/// cases for each direction mirror the two cases in the distance
/// calculation)
inline double LazyTilingAdaptive::_phi_bound(int iphi, double phi, 
                                             int offset) const {
  int row = iphi + offset;
  double d;
  if (offset > 0) {
    if (row < _n_phi) d = _phi_edge[row] - phi;
    else              d = twopi - (phi - _phi_edge[row - _n_phi]);
  } else {
    if (row >= 0)  d = phi - _phi_edge[row+1];
    else           d = twopi - (_phi_edge[row + _n_phi + 1] - phi);
  }
  return d*d*tile_bound_safety_factor;
}

//----------------------------------------------------------------------
/// The phi bounds for the rows around a point, which get worked
/// out only when they are first needed: below(i) and above(i) return
/// the bound for the row that is i rows (i>=1) below or above
/// the one that contains the point.
struct LazyTilingAdaptive::PhiBounds {
  PhiBounds(const LazyTilingAdaptive * tiling_in, int iphi_in, double phi_in) :
    tiling(tiling_in), iphi(iphi_in), phi(phi_in), n_below(0), n_above(0) {}
  inline double below(int i) {
    while (n_below < i) {
      n_below++; 
      bounds_below[n_below] = tiling->_phi_bound(iphi, phi, -n_below);
    }
    return bounds_below[i];
  }
  inline double above(int i) {
    while (n_above < i) {
      n_above++; 
      bounds_above[n_above] = tiling->_phi_bound(iphi, phi, n_above);
    }
    return bounds_above[i];
  }
private:
  const LazyTilingAdaptive * tiling;
  int    iphi;
  double phi;
  int    n_below, n_above;
  double bounds_below[max_reach+1], bounds_above[max_reach+1];
};

//----------------------------------------------------------------------
/// calls scan(begin, end) for the range(s) of entries that correspond
/// to the tiles in the given column, from row_lo to row_hi
/// inclusive. The rows may be outside the range 0..._n_phi-1 (by
/// up to _reach_phi), in which case periodicity in phi is accounted for.
///
/// When there are just a few rows, the entries of all their tiles
/// are examined in one go, including any unused entries in those
/// tiles. With many rows it is instead worth going through the
/// tiles one by one, so as to skip the unused entries. This is
/// relevant notably for the anti-kt algorithm at high multiplicities:
/// a hard jet that has absorbed everything in its vicinity is
/// surrounded by a large region of tiles that are now empty and that
/// the search for its next neighbour needs to get across.
template<class Scan> 
inline void LazyTilingAdaptive::_scan_rows(int column, int row_lo, 
                                           int row_hi, Scan & scan) const {
  const int * start = &_tile_start[column*_n_phi];
  if (row_hi - row_lo + 1 > max_rows_scanned_in_one_go) {
    const int * count = &_tile_count[column*_n_phi];
    for (int i = row_lo; i <= row_hi; i++) {
      int row = i;
      if      (row < 0)       row += _n_phi;
      else if (row >= _n_phi) row -= _n_phi;
      if (count[row] > 0) scan(start[row], start[row] + count[row]);
    }
    return;
  }
  if (row_lo < 0) {
    scan(start[row_lo + _n_phi], start[_n_phi]);
    row_lo = 0;
  }
  if (row_hi >= _n_phi) {
    scan(start[0], start[row_hi - _n_phi + 1]);
    row_hi = _n_phi - 1;
  }
  scan(start[row_lo], start[row_hi+1]);
}

//----------------------------------------------------------------------
/// functor that looks through a range of entries for the one that is
/// closest to (eta,phi) and closer than best
struct LazyTilingAdaptive::NNSearch {
  const double * etas, * phis;
  double eta, phi;
  double best;
  int    best_entry;
  inline void operator()(int begin, int end) {
    for (int k = begin; k < end; k++) {
      double dist = geometric_distance(eta, phi, etas[k], phis[k]);
      if (dist < best) {best = dist; best_entry = k;}
    }
  }
};

//----------------------------------------------------------------------
/// Finds the nearest neighbour of the jet in islot (which must
/// already be in its tile) and records it, together with the
/// distance to it (_R2 if there is no jet within R).
void LazyTilingAdaptive::_search_NN(int islot) {
  const Slot & slot = _slots[islot];
  const int ieta = slot.ieta, iphi = slot.iphi, entry = slot.entry;
  const double eta = _entry_eta[entry], phi = _entry_phi[entry];
  NNSearch search = {&_entry_eta[0], &_entry_phi[0], eta, phi, _R2, -1};

  // temporarily turn the jet's own entry into padding, so that the
  // search does not find it
  _entry_eta[entry] = padding_eta;

  // first search the jet's own tile
  int itile = ieta*_n_phi + iphi;
  search(_tile_start[itile], _tile_start[itile+1]);

  // then the rest of its column, extending in each direction as far as
  // there are tiles that could hold a jet closer than the best so far
  PhiBounds phi_bounds(this, iphi, phi);
  int n_below = 0, n_above = 0;
  while (n_below < _reach_phi && phi_bounds.below(n_below+1) < search.best) n_below++;
  if (n_below > 0) _scan_rows(ieta, iphi - n_below, iphi-1, search);
  while (n_above < _reach_phi && phi_bounds.above(n_above+1) < search.best) n_above++;
  if (n_above > 0) _scan_rows(ieta, iphi+1, iphi + n_above, search);

  // then the other columns, working outwards in each direction for as
  // long as the columns could hold a jet closer than the best so far
  bool do_lower_columns = true, do_higher_columns = true;
  for (int i = 1; i <= _reach_eta && (do_lower_columns || do_higher_columns); i++) {
    for (int offset = -i; offset <= i; offset += 2*i) {
      if (offset < 0 ? !do_lower_columns : !do_higher_columns) continue;
      double deta2 = _eta_bound(ieta, eta, offset);
      if (!(deta2 < search.best)) {
        if (offset < 0) do_lower_columns = false; else do_higher_columns = false;
        continue;
      }
      // (in what follows, the bounds are never needed for rows
      // further away than those examined in the jet's own column)
      int below = 0, above = 0;
      while (below < n_below && deta2 + phi_bounds.below(below+1) < search.best) below++;
      while (above < n_above && deta2 + phi_bounds.above(above+1) < search.best) above++;
      _scan_rows(ieta + offset, iphi - below, iphi + above, search);
    }
  }

  if (_n_overflow > 0) search(_overflow_start, _overflow_start + _n_overflow);

  _entry_eta[entry] = eta;

  _entry_NN_dist[entry] = search.best;
  _set_NN(islot, (search.best_entry >= 0) ? _entry_slot[search.best_entry] : -1);
  if (entry < _overflow_start) _raise_max_NN_dist(ieta, itile, search.best);
}

//----------------------------------------------------------------------
/// functor that looks through a range of entries for the one that is
/// closest to a new jet at (eta,phi) and closer than best, and that
/// additionally checks whether the new jet is closer to any of the
/// entries than their stored NN distance
struct LazyTilingAdaptive::NewJetScan {
  LazyTilingAdaptive * tiling;
  const double * etas, * phis, * NN_dists;
  double eta, phi;
  double best;
  int    best_entry;
  int    new_jet_slot;
  inline void operator()(int begin, int end) {
    for (int k = begin; k < end; k++) {
      double dist = geometric_distance(eta, phi, etas[k], phis[k]);
      if (dist < NN_dists[k]) tiling->_new_jet_is_NN_of(k, dist, new_jet_slot);
      if (dist < best) {best = dist; best_entry = k;}
    }
  }
};

//----------------------------------------------------------------------
/// records the fact that the new jet is the NN of the jet in the
/// given entry (this holds whether or not that jet's NN information
/// was up to date: the new jet is closer than a lower bound on the
/// distance to any other jet)
void LazyTilingAdaptive::_new_jet_is_NN_of(int entry, double dist, int new_jet_slot) {
  _entry_NN_dist[entry] = dist;
  int islot = _entry_slot[entry];
  _set_NN(islot, new_jet_slot);
  _flag_for_update(islot);
}

//----------------------------------------------------------------------
/// For a new jet at eta,phi (which goes in the tile ieta,iphi, but
/// has not yet been added to it):
///
/// - finds its nearest neighbour, returning the distance and slot in
///   best and best_slot (_R2 and -1 if there is none within R)
///
/// - establishes whether the new jet is closer to any existing jet
///   than that jet's stored NN distance and if so updates that jet's
///   NN information.
///
/// A tile has to be examined if it could contain a jet closer than
/// the best found so far, or if it could contain a jet whose stored
/// NN distance is larger than the distance to the new jet, i.e. if
/// the distance to the tile is smaller than the tile's max_NN_dist.
void LazyTilingAdaptive::_scan_for_new_jet(int islot, int ieta, int iphi,
                                           double eta, double phi,
                                           double & best, int & best_slot) {
  NewJetScan scan = {this, &_entry_eta[0], &_entry_phi[0], &_entry_NN_dist[0],
                     eta, phi, _R2, -1, islot};

  // the jet's own tile is always examined
  int itile = ieta*_n_phi + iphi;
  scan(_tile_start[itile], _tile_start[itile+1]);

  // then the rest of its column and the other columns. Each time we
  // establish the range of rows that contains all the tiles that
  // need to be examined: for a column whose bound is deta2 these lie
  // among the rows for which the tile's bound is below the larger
  // of the best distance so far and the column's max_NN_dist.
  PhiBounds phi_bounds(this, iphi, phi);
  bool do_lower_columns = true, do_higher_columns = true;
  for (int i = 0; i <= _reach_eta && (do_lower_columns || do_higher_columns); i++) {
    for (int offset = -i; offset <= i; offset += 2*i) {
      double deta2 = 0.0;
      if (i > 0) {
        if (offset < 0 ? !do_lower_columns : !do_higher_columns) continue;
        deta2 = _eta_bound(ieta, eta, offset);
        if (!(deta2 < _R2)) {
          if (offset < 0) do_lower_columns = false; else do_higher_columns = false;
          continue;
        }
      }
      int column = ieta + offset;
      double column_limit = max(scan.best, _column_max_NN_dist[column]);
      const double * max_NN_dist = &_tile_max_NN_dist[column*_n_phi];
      // find the furthest row in each direction that needs to be examined
      int n_below = 0, n_above = 0;
      for (int j = 1; j <= _reach_phi; j++) {
        double bound = deta2 + phi_bounds.below(j);
        if (!(bound < column_limit)) break;
        int row = (iphi - j >= 0) ? iphi - j : iphi - j + _n_phi;
        if (bound < scan.best || bound < max_NN_dist[row]) n_below = j;
      }
      for (int j = 1; j <= _reach_phi; j++) {
        double bound = deta2 + phi_bounds.above(j);
        if (!(bound < column_limit)) break;
        int row = (iphi + j < _n_phi) ? iphi + j : iphi + j - _n_phi;
        if (bound < scan.best || bound < max_NN_dist[row]) n_above = j;
      }
      if (i == 0) {
        // (the jet's own tile has already been done)
        if (n_below > 0) _scan_rows(column, iphi - n_below, iphi-1, scan);
        if (n_above > 0) _scan_rows(column, iphi+1, iphi + n_above, scan);
        break;
      } else {
        // the tile in the same row as the jet must be included if
        // it needs to be examined itself, or if there are tiles to be
        // examined on both sides of it
        bool centre = deta2 < scan.best || deta2 < max_NN_dist[iphi];
        if      (centre || (n_below > 0 && n_above > 0)) _scan_rows(column, iphi - n_below, iphi + n_above, scan);
        else if (n_below > 0)                            _scan_rows(column, iphi - n_below, iphi-1, scan);
        else if (n_above > 0)                            _scan_rows(column, iphi+1, iphi + n_above, scan);
      }
    }
  }

  if (_n_overflow > 0) scan(_overflow_start, _overflow_start + _n_overflow);

  best = scan.best;
  best_slot = (scan.best_entry >= 0) ? _entry_slot[scan.best_entry] : -1;
}


//======================================================================
//
//                     The clustering
//
//======================================================================

void LazyTilingAdaptive::run() {
  int n = _jets.size();
  if (n == 0) return;

  _initialise();

  vector<double> dis(n);
  for (int i = 0; i < n; i++) dis[i] = _di(i);
  MinFinder minfinder(dis);

#ifdef FASTJET_LAZYTILINGADAPTIVE_CHECKS
  _check_consistency("after initialisation");
#endif

  while (n > 0) {
    int jetA = minfinder.min_slot();

    // If the jet that was recorded as jetA's NN has disappeared in the
    // meantime, the d_i that we have for jetA is only a lower bound on
    // its true value: establish its true NN and d_i, and start again
    // (the jet with the smallest d_i may then be a different one).
    //
    // Once we get past this point, jetA's d_i is exact and is no
    // larger than the lower bounds on the d_i of all other jets,
    // i.e. it is the smallest of all the d_ij and d_iB.
    if (!_NN_is_current(jetA)) {
      _search_NN(jetA);
      minfinder.update(jetA, _di(jetA));
      minfinder.refresh();
      continue;
    }

    double dij_min = minfinder.min_value() * _invR2;
    int    jetB    = _slots[jetA].NN;

    if (jetB >= 0) {
      // jet-jet recombination. As in the other tiled strategies, it
      // is the lower of the two slots (jetB) that will hold the new jet
      if (jetA < jetB) std::swap(jetA, jetB);

      int nn; // new jet index
      _cs.plugin_record_ij_recombination(_slots[jetA].jets_index,
                                         _slots[jetB].jets_index, dij_min, nn);

      // the two old jets disappear (the jets that had them as their
      // NN get dealt with only if and when they come up as jetA)
      _remove_from_tile(jetA);
      _remove_from_tile(jetB);
      minfinder.remove(jetA);
      _slots[jetA].jets_index = -1;

      // set up the new jet
      const PseudoJet & newjet = _jets[nn];
      double eta = newjet.rap();
      double phi = newjet.phi_02pi();
      _slots[jetB].kt2 = _cs.jet_scale_for_algorithm(newjet);
      _slots[jetB].jets_index = nn;
      int ieta, iphi;
      _tile_coordinates(eta, phi, ieta, iphi);

      // find its NN and see whether it is the new NN of other jets
      double NN_dist;
      int    NN_slot;
      _flag_for_update(jetB);
      _scan_for_new_jet(jetB, ieta, iphi, eta, phi, NN_dist, NN_slot);
      _add_to_tile(jetB, ieta, iphi, eta, phi, NN_dist);
      _set_NN(jetB, NN_slot);

    } else {
      // jet-beam recombination
      _cs.plugin_record_iB_recombination(_slots[jetA].jets_index, dij_min);
      _remove_from_tile(jetA);
      minfinder.remove(jetA);
      _slots[jetA].jets_index = -1;
    }

    // pass on the changes in d_i to the min-finder
    while (!_to_update.empty()) {
      int islot = _to_update.back();
      _to_update.pop_back();
      minfinder.update(islot, _di(islot));
      _update_flag[islot] = 0;
    }
    minfinder.refresh();
    n--;

    // revise the tiling if the number of jets has gone down
    // sufficiently, or if the overflow area might not have room for
    // the next jet
    if (n > 0 && (n <= _rebuild_when_n_reaches || 
                  _n_overflow == _overflow_capacity)) _rebuild_tiles(n);

#ifdef FASTJET_LAZYTILINGADAPTIVE_CHECKS
    _check_consistency("in clustering loop");
#endif
  }
}


#ifdef FASTJET_LAZYTILINGADAPTIVE_CHECKS
//----------------------------------------------------------------------
/// brute-force verification of the internal state (for development):
/// throws an Error if anything is inconsistent
void LazyTilingAdaptive::_check_consistency(const char * where) const {
  ostringstream err;
  int n = _slots.size();
  for (int i = 0; i < n && err.str().empty(); i++) {
    const Slot & si = _slots[i];
    if (si.jets_index < 0) continue; // slot no longer in use
    int itile = si.ieta*_n_phi + si.iphi;
    bool in_overflow = si.entry >= _overflow_start;
    if (in_overflow) {
      if (si.entry >= _overflow_start + _n_overflow) err << "slot " << i << " beyond end of overflow; ";
    } else {
      if (si.entry < _tile_start[itile] || si.entry >= _tile_start[itile] + _tile_count[itile]) err << "slot " << i << " not within its tile; ";
    }
    if (_entry_slot[si.entry] != i) err << "slot " << i << " entry mismatch; ";
    double eta = _entry_eta[si.entry], phi = _entry_phi[si.entry];
    if (eta != _jets[si.jets_index].rap() || phi != _jets[si.jets_index].phi_02pi()) err << "slot " << i << " kinematics mismatch; ";
    if (si.kt2 != _cs.jet_scale_for_algorithm(_jets[si.jets_index])) err << "slot " << i << " scale mismatch; ";
    int ieta, iphi;
    _tile_coordinates(eta, phi, ieta, iphi);
    if (ieta != si.ieta || iphi != si.iphi) err << "slot " << i << " in wrong tile; ";
    // brute-force NN distance
    double best = _R2; 
    for (int j = 0; j < n; j++) {
      if (j == i || _slots[j].jets_index < 0) continue;
      const Slot & sj = _slots[j];
      double d = geometric_distance(eta, phi, _entry_eta[sj.entry], _entry_phi[sj.entry]);
      if (d < best) best = d;
    }
    double NN_dist = _entry_NN_dist[si.entry];
    if (_NN_is_current(i)) {
      // the stored information must be exact
      if (NN_dist != best) err << "slot " << i << " has NN_dist " << NN_dist << " but true value is " << best << "; ";
      if (si.NN >= 0) {
        const Slot & sj = _slots[si.NN];
        double d = geometric_distance(eta, phi, _entry_eta[sj.entry], _entry_phi[sj.entry]);
        if (d != NN_dist) err << "slot " << i << " NN_dist does not match distance to its NN; ";
      } else {
        if (NN_dist != _R2) err << "slot " << i << " has no NN but NN_dist != R2; ";
      }
    } else {
      // the stored distance must be a lower bound
      if (!(NN_dist <= best)) err << "slot " << i << " (out-of-date NN) has NN_dist " << NN_dist << " above true value " << best << "; ";
    }
    if (!in_overflow && NN_dist > _tile_max_NN_dist[itile]) err << "slot " << i << " NN_dist exceeds tile max; ";
    if (!in_overflow && NN_dist > _column_max_NN_dist[si.ieta]) err << "slot " << i << " NN_dist exceeds column max; ";
    if (_update_flag[i]) err << "slot " << i << " still flagged; ";
  }
  // tiles: counts, and padding of unused entries
  int n_in_tiles = _n_overflow, n_alive = 0;
  for (int t = 0; t < _n_tiles; t++) {
    n_in_tiles += _tile_count[t];
    if (_tile_start[t] + _tile_count[t] > _tile_start[t+1]) err << "tile " << t << " over capacity; ";
    for (int e = _tile_start[t] + _tile_count[t]; e < _tile_start[t+1]; e++) {
      if (_entry_eta[e] != padding_eta || _entry_NN_dist[e] != 0.0 || _entry_slot[e] != -1) err << "bad padding in tile " << t << "; ";
    }
  }
  if (_n_overflow < 0 || _n_overflow >= _overflow_capacity) err << "overflow area has no room; ";
  for (int i = 0; i < n; i++) n_alive += (_slots[i].jets_index >= 0);
  if (n_in_tiles != n_alive) err << "number of jets in tiles is wrong; ";
  if (!err.str().empty()) throw Error(string("LazyTilingAdaptive inconsistency ") + where + ": " + err.str());
}
#endif // FASTJET_LAZYTILINGADAPTIVE_CHECKS

FASTJET_END_NAMESPACE
