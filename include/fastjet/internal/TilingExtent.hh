#ifndef __FASTJET_TILINGEXTENT_HH__
#define __FASTJET_TILINGEXTENT_HH__

#include "fastjet/ClusterSequence.hh"
#include <cmath>
#include <limits>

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

FASTJET_BEGIN_NAMESPACE      // defined in fastjet/internal/base.hh

//----------------------------------------------------------------------
/// The relative margin by which tiles whose size is tied to R (R, or
/// R/2 for N2MHTLazy25, or R/n for N2LazyAdaptive) are made larger than
/// that size.
///
/// The tiled strategies rely on any two particles that are closer
/// than R being within a fixed number of tiles of each other. With
/// tiles of size exactly R (or R/n) this can fail through rounding
/// errors in the assignment of particles to tiles, for pairs that are
/// separated by R to within rounding error, as happens for particles
/// on a grid whose spacing is commensurate with R. The consequences
/// range from such a pair not being recombined to an internal error
/// ("trying to recombine an object that has previously been
/// recombined").
///
/// The rounding errors in a particle's position, in units of tiles,
/// are a few times epsilon times the number of tiles in rapidity,
/// n_eta. A margin of sqrt(epsilon) (about 1.5e-8 for double) is
/// therefore safe for n_eta up to about 1/(4 sqrt(epsilon)) (about
/// 10^7 for double), far beyond any practical tiling, while making no
/// measurable difference to the tile size. It is expressed in terms
/// of epsilon (rather than as a fixed number) so that it remains valid
/// if the code is adapted to another floating-point type. (Compilers
/// evaluate it at compile time.)
const double tile_size_margin = std::sqrt(std::numeric_limits<double>::epsilon());

//----------------------------------------------------------------------
/// Margins for the lower bounds on distances to tiles in the lazy tiled
/// strategies (N2MHTLazy9, N2MHTLazy9Alt, N2MHTLazy25,
/// N2MHTLazy9AntiKtSeparateGhosts).
///
/// These strategies skip a neighbouring tile when a lower bound on the
/// distance from a particle to that tile exceeds the distance to the
/// particle's current nearest neighbour. The bound is computed from tile
/// centres (or edges) and half sizes, while particles are assigned to
/// tiles with a different calculation, so that through rounding the bound
/// could exceed the distance to a particle in the tile by a few units of
/// epsilon times the magnitudes of the coordinates involved. Then a pair
/// could be missed if its distance was that small, or differed from the
/// nearest-neighbour distance by that little (as happens for particles on
/// grids). The bounds on |deta| and |dphi| are therefore reduced, before
/// being squared, by
///
///  - tile_edge_rel_margin * (3*E + 2*tile_size + R) in rapidity, where E
///    is the largest |rapidity| of the tiled range (the bound only matters
///    for particles within R of the tile, so this covers the magnitudes
///    of all the coordinates involved), set once per tiling;
///
///  - tile_edge_phi_margin = tile_edge_rel_margin * 4pi in azimuth.
///
/// The rounding errors are at most about 6 epsilon times those
/// magnitudes, so the factor 64 leaves an ample margin. Since the
/// margins are also at least 64 epsilon times any |deta| or |dphi| for
/// which the bound matters (thanks to the terms in R and 4pi), the
/// squared bound stays below the distance between two particles despite
/// the rounding in dphi^2+deta^2 (which may differ between the two, e.g.
/// through a fused multiply-add), without a further factor.
const double tile_edge_rel_margin = 64 * std::numeric_limits<double>::epsilon();
const double tile_edge_phi_margin = tile_edge_rel_margin * 4 * pi;

//----------------------------------------------------------------------
/// class to perform a fast analysis of the appropriate rapidity range
/// in which to perform tiling
class TilingExtent {
public:
  /// constructor that takes a ClusterSequence in a state where the
  /// initial particles have been set up, but before clustering has
  /// started.
  TilingExtent(ClusterSequence & cs);

  /// constructor that takes a list of PseudoJets
  TilingExtent(const std::vector<PseudoJet> &particles);

  /// returns the suggested minimum rapidity for the tiling
  double minrap() const {return _minrap;}
  /// returns the suggested maximum rapidity for the tiling
  double maxrap() const {return _maxrap;}

  /// internally, the class bins the particle multiplicity versus
  /// rapidity, in bins of size 1 running roughly from minrap to maxrap
  /// (including overflows); this function returns the sum of squares
  /// of bin contents, which may be informative for deciding strategy
  /// choices.
  double sum_of_binned_squared_multiplicity() const {return _cumul2;}

private:
  double _minrap, _maxrap, _cumul2;

  /// attempts to calculate a sensible rapidity extent for the tiling
  void _determine_rapidity_extent(const std::vector<PseudoJet> & particles);
};

FASTJET_END_NAMESPACE      // defined in fastjet/internal/base.hh

#endif // __FASTJET_TILINGEXTENT_HH__
