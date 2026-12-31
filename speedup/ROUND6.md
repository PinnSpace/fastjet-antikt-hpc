# Round 6 · Explicit area ghosts

The [six-round comparison](results/round6/ghosts.txt) measures the new CPU engine against the local [Round 5](ROUND5.md) implementation. The geometric mean speedup over Round 5 was **3.08× with 25,200 ghosts** and **1.54× with 6,300 ghosts**, including cases where the dispatcher chose the ordinary engine. Across the 14 standard cases without a ghost grid the mean was **0.978×**.

An [independent nine-round repeat](results/round6/fine_repeat.txt) used events 800–847 with new ghost seeds. Across the same six fine-grid cases the geometric mean was **3.42×** over Round 5. The largest gain was at 200 physical particles and R = 0.8 in both runs, with 6.17× and 6.47× respectively.

## Explicit ghost inputs

Times are median wall-clock microseconds per event. Each row covers 48 events, starting at index 500 of the standard files, using [FastJet's ghost generator](src/make_ghosts.cc) with a maximum absolute rapidity of 5 and requested ghost areas of 0.01 and 0.0025. Timing order rotates through the three implementations twice after validation. All three use eight threads on an i3-10100F with GCC 13.3 and `-O3 -march=native -DNDEBUG`. The stock reference is unmodified FastJet 3.6.0 (`5cf898d4`) with prebuilt PseudoJets and its Best strategy. Both raw engines receive identical four-vectors. Other applications were running, so small differences should be treated with caution.

The eligibility column shows the size and radius decision before checking individual events. Every event is timed, including any that fall back. Ratios below 1× indicate a slowdown.

| Physical particles | Ghosts | R | Eligibility | FastJet (µs) | Round 5 (µs) | Round 6 (µs) | vs Round 5 | vs FastJet |
|---:|---:|---:|:---|---:|---:|---:|---:|---:|
| 50 | 6,300 | 0.4 | Ordinary | 1,348.3 | 360.6 | 539.2 | 0.67× | 2.50× |
| 50 | 6,300 | 0.8 | Grid | 1,508.7 | 485.8 | 263.8 | 1.84× | 5.72× |
| 200 | 6,300 | 0.4 | Grid | 1,596.0 | 424.6 | 205.9 | 2.06× | 7.75× |
| 200 | 6,300 | 0.8 | Grid | 1,535.5 | 504.1 | 143.2 | 3.52× | 10.73× |
| 500 | 6,300 | 0.4 | Grid | 1,633.5 | 502.9 | 281.6 | 1.79× | 5.80× |
| 500 | 6,300 | 0.8 | Grid | 1,642.1 | 559.0 | 288.7 | 1.94× | 5.69× |
| 1,000 | 6,300 | 0.4 | Grid | 1,661.0 | 557.6 | 279.2 | 2.00× | 5.95× |
| 1,000 | 6,300 | 0.8 | Ordinary | 2,166.2 | 762.3 | 719.0 | 1.06× | 3.01× |
| 5,000 | 6,300 | 0.4 | Ordinary | 3,005.5 | 1,310.2 | 1,123.1 | 1.17× | 2.68× |
| 5,000 | 6,300 | 0.8 | Ordinary | 3,298.3 | 1,142.3 | 1,197.1 | 0.95× | 2.75× |
| 200 | 25,200 | 0.4 | Grid | 8,212.6 | 3,256.5 | 1,289.5 | 2.52× | 6.37× |
| 200 | 25,200 | 0.8 | Grid | 9,107.0 | 4,764.0 | 772.5 | 6.17× | 11.79× |
| 500 | 25,200 | 0.4 | Grid | 8,388.7 | 3,757.5 | 923.8 | 4.07× | 9.08× |
| 500 | 25,200 | 0.8 | Grid | 9,269.1 | 4,327.6 | 1,114.4 | 3.88× | 8.32× |
| 1,000 | 25,200 | 0.4 | Grid | 8,758.0 | 3,963.0 | 1,126.9 | 3.52× | 7.77× |
| 1,000 | 25,200 | 0.8 | Ordinary | 9,360.5 | 4,238.5 | 4,263.9 | 0.99× | 2.19× |

## Standard workloads

The [seven-round comparison](results/round6/compare.txt) used the same 14 event sizes and radii as in Round 5. Compared with FastJet the geometric means were 4.68× for CPU, 3.64× for GPU and 6.82× for hybrid. Relative to Round 5 the ratios were 0.978×, 0.988× and 1.001× respectively. The GPU kernels are unchanged. Both GPU timings include transfers. Hybrid assigns 40% of events to the GTX 960 and the rest to eight CPU threads.

A [15-round CPU repeat](results/round6/repeat.txt) measured 3.132× against Round 5 with 200 physical particles, 6,300 ghosts and R = 0.8, compared with 3.521× in the main run. The 0.760× result at 50 particles and R = 0.4 without ghosts changed to 1.008× on repeat. Both versions take the same small-event path there.

## Accuracy

- The benchmark compares constituent sets and four-momenta against stock FastJet before timing. The maximum component error relative to jet energy was zero in every timed case, within the 2.2e-16 limit.
- A [separate verifier](src/verify_ghosts.cc) varied R and permuted grid entries to test rejection. The [400 comparisons](results/round6/ghost_check.txt) covered 224 accelerated and 176 ordinary clusterings. All 52,242 jets matched exactly, including pure ghost jets.
- [Direct validation](results/round6/) matched all 1,651,700 jets in 25,158 event comparisons. The [GPU validator](results/round6/verify_gpu.txt) used CPU fallback on 256 events. A fallback aborts the timing harness.
- [Random stress tests](results/round6/verify_stress.txt) matched the single-event engine on 318,880 events. [Stock FastJet](results/round6/ctest.txt) and the [plugin](results/round6/plugin.txt) each passed five CTest cases. The plugin also passed all 88 regression checks. Four of 7,760 histories differed in the order of exactly tied distances.

## Why the shortcut works

FastJet uses extremely soft particles called ghosts to sample jet areas. Their momenta are typically around 10⁻¹⁰⁰ GeV. The [new CPU path](src/fastakt_ghost.hh) checks the actual four-vectors and cell positions. For accepted events, each addition of a ghost rounds back to the same physical four-vector. The code checks every component of every physical intermediate jet. The separation of the grid points also puts ghost–ghost and ghost–beam distances above every physical step.

The physical cluster sequence can therefore be computed once. An intermediate jet exists from birth until its removal by a merge or beam step. Its distance to an unclaimed ghost is constant during that interval. A ghost can join the jet if that distance falls below a physical step during the interval. A tree of interval maxima answers those queries even when the physical distances decrease. The maximum also limits the search radius for the jet.

Jets are considered in birth order. A ghost already taken before a new jet appeared cannot switch to it. Otherwise the closer eligible jet wins. The code checks the maximum from the previous candidate's birth until the new candidate's birth to tell these cases apart. It transfers the winning jet's final label to the ghost, then runs the ordinary engine on unclaimed ghosts to preserve pure ghost jets.

The shortcut requires a trailing, ordered grid over |y| < 5, at least 3,000 ghosts, 0.1 ≤ R ≤ 1.2 and 20 ≤ N<sub>physical</sub> R² ≤ 400. These are implementation and performance limits. Ambiguous comparisons, unsuitable momenta and unexpected grid layouts use the ordinary engine. The earlier scan-based implementation remains available for those cases.

## Scope

The [raw engine](src/fastakt.hh) and the CPU batch API can use this path. It produces complete jet four-vectors and constituent labels. The FastJet plugin still uses the full clustering history. The timings cover clustering with explicit ghost inputs. They exclude generating the ghosts and calculating area observables. The GTX 960 kernel accepts at most 6,000 particles, below the smallest grid in this test. The standard suite includes GPU measurements with transfers and hybrid measurements.

## Reproduction

Use the unmodified FastJet 3.6.0 release build, data files and GPU dependencies described in [Round 3](ROUND3.md#reproduction). The previous reference is the local Round 5 source. To reconstruct it from this tree, keep the Round 5 clustering headers and restore the pre-ghost dispatcher from `593ebe4f`. The timing run used a separate copy of the entire local source before editing.

```bash
set -eo pipefail
export FASTJET_SOURCE=$PWD/build/r3/fj FASTJET_BUILD=$PWD/build/r3/release
export FASTJET_DATA=$PWD/build/validation/data FASTAKT_BIN=$PWD/build/r6/bin
export FASTAKT_PREVIOUS_GPU=$PWD/build/r6/reference
export FASTAKT_PREVIOUS=$FASTAKT_PREVIOUS_GPU/fastakt.hh
mkdir -p "$FASTAKT_PREVIOUS_GPU" build/r6/holdout
cp speedup/src/*.{hh,cu} "$FASTAKT_PREVIOUS_GPU/"
git show 593ebe4f:speedup/src/fastakt.hh > "$FASTAKT_PREVIOUS"
export OMP_PROC_BIND=true OMP_PLACES=threads OMP_WAIT_POLICY=PASSIVE OMP_DYNAMIC=false
bash speedup/build.sh
ctest --test-dir "$FASTJET_BUILD" --output-on-failure
bash speedup/plugin/run_tests.sh
for test in verify_single verify_batch2 verify_batch3 verify_batch3_single verify_gpu; do
  "$FASTAKT_BIN/$test" build/speedup/ev/n 256 all
done
for i in {0..5}; do "$FASTAKT_BIN/verify_stress" "$i" "$((31000+i))" 35; done
for n in 50 200 500 1000 5000; do
  "$FASTAKT_BIN/make_ghosts" build/r3/ev/n$n.bin build/r6/holdout/g$n.bin 48 0.01 500
done
for n in 200 500 1000; do
  "$FASTAKT_BIN/make_ghosts" build/r3/ev/n$n.bin build/r6/holdout/f$n.bin 48 0.0025 500
done
inputs=(build/r6/holdout/{g50,g200,g500,g1000,g5000,f200,f500,f1000}.bin)
"$FASTAKT_BIN/verify_ghosts" "${inputs[@]}"
g++ -std=c++17 -O3 -march=native -DNDEBUG -fopenmp \
  -I"$FASTJET_BUILD/include" -I"$FASTJET_SOURCE/include" \
  -DPREVIOUS="\"$FASTAKT_PREVIOUS\"" speedup/src/bench_compare.cc \
  -L"$FASTJET_BUILD/src" -lfastjet -Wl,-rpath,"$FASTJET_BUILD/src" -o build/r6/cpu_bench
"$FASTAKT_BIN/bench_compare" 7 build/r3/ev/n{50,100,200,500,1000,2000,5000}.bin
build/r6/cpu_bench 6 "${inputs[@]}"
build/r6/cpu_bench 15 build/r3/ev/n{50,100,200,500}.bin build/r6/holdout/{g50,g200}.bin
mkdir -p build/r6/independent
for n in 200 500 1000; do
  "$FASTAKT_BIN/make_ghosts" build/r3/ev/n$n.bin build/r6/independent/f$n.bin 48 0.0025 800
done
build/r6/cpu_bench 9 build/r6/independent/f{200,500,1000}.bin
```
