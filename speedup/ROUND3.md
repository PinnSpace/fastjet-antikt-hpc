# Anti-kt performance against FastJet 3.6.0

**The hybrid engine exceeded 10× for N = 50 and 100 at both radii.** The eight-thread CPU engine reached 9.725×, the GPU alone 6.512× and the combination 12.975×. These are measured peaks, with no claim of a theoretical maximum. The new CPU engine achieved a 1.062× geometric mean speedup over the previous implementation, weighting all 14 cases equally. The largest gain was 1.246× at N = 5,000 and R = 0.8.

A [31-round repeat](results/round3/repeat.txt) confirmed all four small-event hybrid gains above 10× (10.718–11.836×). At N = 50 and R = 0.4 the new CPU engine took 8.2% longer than the previous engine in the main run and 10.0% less time in the repeat. At N = 100 and R = 0.4 it took about 1–2% longer in both runs. The main table retains the original 15-round results for every size.

For users of the [PseudoJet interface](results/round3/pseudojet.txt), the drop-in plugin achieved 1.02–1.34× on eight threads at N = 50, 500 and 5,000. The batch API achieved 1.13–1.89× with copied inputs and 1.70–2.21× with moved inputs. These timings include result destruction. The hybrid path is in the benchmark and uses the raw engines directly. The plugin remains CPU-only.

## Measured throughput

Times are median microseconds per event. The three speedup columns use the same eight-thread FastJet reference. The last column compares the new CPU path with the previous CPU path, both at eight threads. A value below 1 means the new version was slower.

| N | R | FastJet | CPU | CPU gain | GPU | GPU gain | CPU + GPU | Combined gain | CPU vs previous |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 0.4 | 4.565 | 0.575 | 7.94× | 0.701 | 6.51× | 0.352 | 12.97× | 0.92× |
| 50 | 0.8 | 4.440 | 0.457 | 9.72× | 0.792 | 5.61× | 0.390 | 11.38× | 1.11× |
| 100 | 0.4 | 8.264 | 1.200 | 6.89× | 1.449 | 5.70× | 0.759 | 10.88× | 0.99× |
| 100 | 0.8 | 9.606 | 1.369 | 7.02× | 1.804 | 5.33× | 0.907 | 10.59× | 1.13× |
| 200 | 0.4 | 17.167 | 3.814 | 4.50× | 4.283 | 4.01× | 2.259 | 7.60× | 1.02× |
| 200 | 0.8 | 19.803 | 3.916 | 5.06× | 5.324 | 3.72× | 2.580 | 7.67× | 1.02× |
| 500 | 0.4 | 47.839 | 12.525 | 3.82× | 17.328 | 2.76× | 8.523 | 5.61× | 1.02× |
| 500 | 0.8 | 53.492 | 14.979 | 3.57× | 22.172 | 2.41× | 10.893 | 4.91× | 1.05× |
| 1000 | 0.4 | 103.051 | 28.607 | 3.60× | 39.859 | 2.58× | 19.011 | 5.42× | 1.06× |
| 1000 | 0.8 | 117.624 | 35.551 | 3.31× | 52.624 | 2.23× | 24.797 | 4.74× | 1.06× |
| 2000 | 0.4 | 236.938 | 66.476 | 3.56× | 88.716 | 2.67× | 41.988 | 5.64× | 1.07× |
| 2000 | 0.8 | 264.163 | 80.637 | 3.28× | 130.004 | 2.03× | 58.343 | 4.53× | 1.17× |
| 5000 | 0.4 | 895.464 | 269.595 | 3.32× | 317.126 | 2.82× | 165.046 | 5.43× | 1.04× |
| 5000 | 0.8 | 969.961 | 331.149 | 2.93× | 507.755 | 1.91× | 239.741 | 4.05× | 1.25× |

[Full measurements](results/round3/compare.txt) include event counts and timings for the previous CPU engine. Every checked four-vector had zero measured error. Small differences can reflect desktop activity, clock changes and scheduling. These measurements establish performance on this workload and hardware only.

## Changes

- For up to 64 particles, the eight-event AVX2 engine keeps input order and avoids rapidity sorting and an indirect lookup. It reduces the initial minima across eight events together.
- The medium-event engine computes a separate initial search window per particle with SIMD. It filters candidates before exact comparisons and falls back to the single-event engine if a dense search would overflow the 10-bit row index. The window margin covers forward rapidities even at small R. Merged momenta now use offsets within the allocated buffer.
- The single-event engine invalidates both parents before searching. Dense events use a smaller initial window with a conservative distance bound. Unresolved candidates still receive a full search. A seed reuses its overflow slot until the chain ends.
- Both CUDA kernels reserve output space using the number of particles minus the number of merges. This removes one pass over the roots. The small-event kernel uses shared memory for root labels. The host now tracks pending downloads separately for each CUDA stream slot.
- The stress test checks both directions of the constituent mapping and all four momentum components. The plugin's near-collinear test now enforces the requested 2.2e-16 limit.

A second optimization pass tried conditional AVX2 gathers for small events, selective minimum updates for medium events and delayed slot allocation for long merge chains. The paired trials showed mixed gains and regressions. Those variants are excluded from the final build.

## Measurement protocol

The reference is the unmodified release tag `fastjet-3.6.0` (5cf898d404a26e13c71ef7d5ffa2ed4322011242), including the tagged SISCone dependency. The previous CPU engine comes from 1947d870. All CPU builds use GCC 13.3 with `-O3 -march=native -DNDEBUG` on an i3-10100F (four cores, eight hardware threads). The GPU is a GTX 960. All tests use anti-kt with E-scheme recombination.

[bench_compare.cc](src/bench_compare.cc) measures wall time per event on identical inputs. There are 1,000 base events at each N. For N = 50, 100 and 200, whole-event azimuthal rotations in 0.7 radian increments extend the batches to 8,000, 4,000 and 2,000 events respectively. These rotations amortize launch overhead without increasing the number of independent physics samples. It rotates method order and reports the median of 15 rounds after warm-up. Both CPU implementations use eight OpenMP threads. FastJet gets prebuilt PseudoJets and uses Best, ClusterSequence and inclusive_jets. The optimized engines take raw four-vectors and produce momenta and particle labels. Times exclude input preparation, compilation, validation and initial buffer allocation. The ratios apply to the raw engines. They do not predict the speedup of the drop-in plugin.

GPU times include upload from pinned host memory, execution and download of jets, labels and merge records. Hybrid execution sends the first 40% of events to the GPU and processes the remainder on eight CPU threads, including the submitting thread. All configurations check every event against FastJet before timing, matching constituent sets independently of jet order and requiring each absolute component difference divided by the reference jet energy to be at most 2.2e-16. A GPU fallback aborts the benchmark. Timed rounds also check total jet counts.

## Validation

The [stress test](results/round3/verify_stress.txt) found zero differences in 1,213,400 generated events across six shapes, with an extra seed for small events. This compares the batch engines with the single-event engine, which is checked separately against FastJet. The 1,000–3,000 particle shape skips the small-event engine. Runs are time-limited, so the event count varies.

The [reference CTest run](results/round3/ctest.txt) passed 5/5. The [plugin tests](results/round3/plugin.txt) exercise FastJet through the shim, in addition to testing the public plugin and batch API. All five CTest cases and all 88 available MD5 regressions passed through the shim, including 14 anti-kt checks across strategies, areas and backgrounds. Of 7,760 plugin clusterings, 7,756 had bit-identical histories and four ordered exactly tied distances differently.

The direct comparison programs checked **25,158 event cases** across five engine configurations. They share test inputs, so these are repeated comparisons across configurations. All constituent sets matched and all 1,651,700 jet four-vectors matched component by component. The GPU test used its CPU fallback on 256 ultra-soft events. Every GPU-computed jet matched the momentum reconstructed from the merge history. The separate benchmark rejects fallback events.

| Configuration | Event cases | Jets |
|---|---:|---:|
| [Single event](results/round3/verify_single.txt) | 5,254 | 358,226 |
| [Eight-event SIMD](results/round3/verify_batch2.txt) | 4,864 | 308,799 |
| [Interleaved](results/round3/verify_batch3.txt) | 4,864 | 308,799 |
| [Interleaved, one at a time](results/round3/verify_batch3_single.txt) | 4,864 | 308,799 |
| [GPU including fallback](results/round3/verify_gpu.txt) | 5,312 | 367,077 |

The momentum tolerance applies to jet four-vectors. Individual recombination distances can differ, especially for nearly collinear inputs, where the largest reported relative difference in a distance was 1e-4. The [dense boundary test](results/round3/boundaries.txt) also passed 1,248 comparisons at sizes around 64, 300 and 1,024, plus 1,500 and 2,000. It covers rapidity near 0 and ±11 and the azimuth wrap.

The [input checksums](results/round3/events.sha256) cover both the original validation files and the regenerated timing files. The original inputs were reproduced byte for byte by compiling only the input generator without native instruction selection. Rotation rounding in the pileup generator differs with native compilation. Each comparison uses the same inputs for every method.

## Reproduction

Run from the repository root with the SISCone submodule initialized, validation data in `build/validation/data`, and NVRTC as described in [build.sh](build.sh). Use an empty output directory. The release sources and previous engine are exported separately.

```bash
set -euo pipefail
out=$PWD/build/r3
export FASTJET_SOURCE=$out/fj FASTJET_BUILD=$out/release FASTAKT_BIN=$out/bin
export FASTAKT_PREVIOUS=$out/speedup/src/fastakt.hh FASTJET_DATA=$PWD/build/validation/data
mkdir -p "$FASTJET_SOURCE" "$out/ev"
git archive fastjet-3.6.0 | tar -x -C "$FASTJET_SOURCE"
git -C plugins/SISCone/siscone archive "$(git rev-parse fastjet-3.6.0:plugins/SISCone/siscone)" |
  tar -x -C "$FASTJET_SOURCE/plugins/SISCone/siscone"
git archive 1947d870 speedup | tar -x -C "$out"
cmake -S "$FASTJET_SOURCE" -B "$FASTJET_BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS=-march=native -DFASTJET_ENABLE_ALLCXXPLUGINS=ON
cmake --build "$FASTJET_BUILD" -j4
ctest --test-dir "$FASTJET_BUILD" --output-on-failure
bash speedup/build.sh
"$FASTAKT_BIN/make_events" "$FASTJET_DATA/Pythia-PtMin50-LHC-1000ev.dat" \
  "$FASTJET_DATA/pythia8-lhc14-minbias-allbatches.dat.gz" "$out/ev/n" 1000
# Reproduce the original validation files separately. Only this input
# generator omits -march=native. The engines all use the same flags.
mkdir -p "$out/nonative"
g++ -O3 -std=c++17 -DNDEBUG speedup/src/make_events.cc -o "$out/nonative/make_events"
"$out/nonative/make_events" "$FASTJET_DATA/Pythia-PtMin50-LHC-1000ev.dat" \
  "$FASTJET_DATA/pythia8-lhc14-minbias-allbatches.dat.gz" "$out/nonative/n" 1000
export FASTAKT_EVENTS=$out/nonative
bash speedup/plugin/run_tests.sh
for test in verify_single verify_batch2 verify_batch3 verify_batch3_single verify_gpu; do
  "$FASTAKT_BIN/$test" "$FASTAKT_EVENTS/n" 256 all
done
g++ -std=c++17 -O3 -march=native -DNDEBUG -fopenmp \
  -I"$FASTJET_BUILD/include" -I"$FASTJET_SOURCE/include" speedup/src/bench_compare.cc \
  -L"$FASTJET_BUILD/src" -lfastjet -Wl,-rpath,"$FASTJET_BUILD/src" -o "$out/edges"
python3 speedup/check_boundaries.py "$out/edges"
for i in {0..5}; do
  "$FASTAKT_BIN/verify_stress" "$i" "$((31000+i))" 60
done
"$FASTAKT_BIN/verify_stress" 2 41002 30
export OMP_PROC_BIND=true OMP_PLACES=threads OMP_WAIT_POLICY=PASSIVE OMP_DYNAMIC=false
"$FASTAKT_BIN/bench_compare" 15 "$out"/ev/n{50,100,200,500,1000,2000,5000}.bin
"$FASTAKT_BIN/bench_compare" 31 "$out"/ev/n{50,100}.bin
"$FASTAKT_BIN/bench_plugin" "$out"/ev/n{50,500,5000}.bin
```
