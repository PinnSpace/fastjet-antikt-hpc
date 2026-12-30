# Round 4 · Gains over the original optimized anti-kt engines

**The additional 10× target was not reached.** Compared with the optimized code from commit `1947d870`, the eight-thread CPU engine achieved a geometric mean speedup of **1.108×** over the 14 size and radius combinations. The corresponding GPU and hybrid gains were **1.034×** and **1.081×**. Each case has equal weight. These measurements do not establish a theoretical limit.

The strongest CPU result was at N = 5,000 and R = 0.8. Time fell from 425.826 to 292.159 microseconds per event. A tenfold improvement would require 42.583 microseconds. The separate comparison with round 3 measured 325.718 to 291.146 microseconds for the same case.

## Speedup by event size

The first three ratios compare each method with its original optimized version. The final column compares the CPU with round 3. Values below 1× indicate a slowdown.

| Particles | R | CPU, 8 threads | GPU | CPU + GPU | CPU vs round 3 |
|---:|---:|---:|---:|---:|---:|
| 50 | 0.4 | 1.106× | 1.027× | 1.023× | 1.035× |
| 50 | 0.8 | 1.074× | 1.005× | 1.010× | 0.835× |
| 100 | 0.4 | 1.033× | 0.873× | 1.007× | 1.002× |
| 100 | 0.8 | 1.029× | 1.116× | 1.013× | 1.007× |
| 200 | 0.4 | 1.028× | 1.014× | 1.043× | 0.964× |
| 200 | 0.8 | 1.017× | 0.934× | 1.145× | 1.333× |
| 500 | 0.4 | 1.073× | 1.072× | 1.035× | 0.997× |
| 500 | 0.8 | 1.092× | 1.072× | 1.112× | 1.685× |
| 1000 | 0.4 | 1.129× | 1.075× | 1.228× | 1.037× |
| 1000 | 0.8 | 1.178× | 1.083× | 1.067× | 1.107× |
| 2000 | 0.4 | 1.161× | 1.031× | 1.156× | 1.167× |
| 2000 | 0.8 | 1.154× | 1.070× | 1.057× | 0.996× |
| 5000 | 0.4 | 1.046× | 1.045× | 1.043× | 0.982× |
| 5000 | 0.8 | 1.458× | 1.088× | 1.236× | 1.119× |
| **Geometric mean** | | **1.108×** | **1.034×** | **1.081×** | **1.075×** |

The [21-round check against round 3](results/round4/repeat_checkpoint.txt) did not reproduce the 1.685× result at N = 500 and R = 0.8. It measured 0.978×. The small-event [repeat against the original engines](results/round4/repeat.txt) also showed variation, including a CPU slowdown to 0.907× at N = 100 and R = 0.4. The table retains the full seven-round run. Treat the small-event differences and the round 3 mean with caution.

## Accuracy and tests

- [Direct comparisons](results/round4) against FastJet 3.6.0 covered 25,158 event cases across the five verification programs, with some inputs shared between programs. All 1,651,700 jets matched in constituents and all four momentum components. The [GPU validator](results/round4/verify_gpu.txt) used its CPU fallback on 256 events. GPU output also matched the four-vectors reconstructed from the merge records.
- [Random stress tests](results/round4/verify_stress.txt) compared batch outputs with the single-event engine on 994,736 generated events. No jet or momentum mismatches were reported. The [dense boundary tests](results/round4/boundaries.txt) passed all 1,248 comparisons against FastJet.
- The [unmodified reference](results/round4/ctest.txt) passed all five CTest cases. With the [plugin loaded](results/round4/plugin.txt), all five passed again along with all 88 available regression checks, including 14 anti-kt checks.
- The 2.2e-16 tolerance is for momentum components relative to jet energy. It does not apply to recombination distances. Near-collinear inputs had relative distance differences up to 1e-4. Four of 7,760 plugin clusterings ordered exactly tied distances differently.

## What changed

- **Dense CPU events.** During a chain of merges the seed moves while other jets can only disappear. The engine saves up to 64 candidates from one neighborhood search. If the seed moves by Δ and the search covered radius ρ, any omitted candidate must still be at least ρ − Δ away. A second bound checks whether a harder jet might need its neighbor updated. Any uncertainty triggers the full search. A density threshold limits the cost of building the list.
- **Medium CPU events.** The single-event path in the interleaved engine keeps the merged four-vector in registers whenever its upper distance bound is strictly below the lower bound of every competitor. A new search for the minimum is needed if the removed partner was the previous winner. Ambiguity and tile rebuilds end the shortcut.
- **CUDA.** For tiled events, only the two parent blocks can lose an existing minimum. When the new jet occupies a hole in a third block, the kernel inserts one key into its two cached minima. This replaces scanning and reducing that block again.
- **Small CPU events.** The existing round 3 SIMD path remains in use. Differences against the round 3 checkpoint in that path can reflect timing noise or compiler layout.

## How to read the measurements

[Paired measurements](results/round4/compare.txt) use the same events for all seven methods. Each rotates through every position in the timing order over seven rounds after warm-up. Times are median wall-clock microseconds per event. CPU-only tests use eight OpenMP threads. The GPU runs include pinned-memory transfers in both directions. Both hybrid runs send 40% of events to the GTX 960 and use eight CPU threads for the remainder. Both CUDA versions use the same host transfer code and context, including the round 3 transfer-length fix. This compares changes to kernels with equivalent host-side work. It does not measure the old dynamic scheduler.

The original optimized reference is the CPU code and CUDA kernels from commit `1947d870`. The [separate checkpoint run](results/round4/checkpoint.txt) pairs the new CPU engine with a local snapshot from immediately before round 4. The stock reference is unmodified FastJet 3.6.0, tag commit `5cf898d4`, built with GCC 13.3, `-O3 -march=native -DNDEBUG`, on an i3-10100F. FastJet uses prebuilt PseudoJets and its Best strategy. The optimized engines operate on raw four-vectors. The plugin is tested for correctness separately. Raw throughput ratios do not apply to the drop-in plugin.

The timing inputs are the same as in [round 3](ROUND3.md), including rotations for small events. The warm-up checks every event against the release for each method. A non-bijective constituent mapping, a four-vector component error above 2.2e-16 relative to jet energy, or a GPU fallback stops the benchmark. Timed rounds check total jet counts. Background activity, sustained clock rates and scheduling can affect small differences.

## Reproduction

Start from the round 3 release build, validation data, original source export and generated events as described in [the build instructions](ROUND3.md#reproduction). The previous CPU header and the directory containing the previous CUDA kernels are separate build inputs. The checkpoint comparison additionally requires the local round 3 snapshot in `build/r4/round3`.

```bash
set -euo pipefail
export FASTJET_SOURCE=$PWD/build/r3/fj FASTJET_BUILD=$PWD/build/r3/release
export FASTJET_DATA=$PWD/build/validation/data FASTAKT_BIN=$PWD/build/r4/final
export FASTAKT_PREVIOUS=$PWD/build/r3/speedup/src/fastakt.hh
export FASTAKT_PREVIOUS_GPU=$PWD/build/r3/speedup/src
export OMP_PROC_BIND=true OMP_PLACES=threads OMP_WAIT_POLICY=PASSIVE OMP_DYNAMIC=false
bash speedup/build.sh
ctest --test-dir "$FASTJET_BUILD" --output-on-failure
bash speedup/plugin/run_tests.sh
for test in verify_single verify_batch2 verify_batch3 verify_batch3_single verify_gpu; do
  "$FASTAKT_BIN/$test" build/speedup/ev/n 256 all
done
for i in {0..5}; do "$FASTAKT_BIN/verify_stress" "$i" "$((31000+i))" 35; done
"$FASTAKT_BIN/verify_stress" 2 41002 30
events=(build/r3/ev/n{50,100,200,500,1000,2000,5000}.bin)
"$FASTAKT_BIN/bench_compare" 7 "${events[@]}"
g++ -std=c++17 -O3 -march=native -DNDEBUG -fopenmp \
  -I"$FASTJET_BUILD/include" -I"$FASTJET_SOURCE/include" \
  -DPREVIOUS="\"$PWD/build/r4/round3/src/fastakt.hh\"" speedup/src/bench_compare.cc \
  -L"$FASTJET_BUILD/src" -lfastjet -Wl,-rpath,"$FASTJET_BUILD/src" -o "$FASTAKT_BIN/checkpoint"
python3 speedup/check_boundaries.py "$FASTAKT_BIN/checkpoint"
"$FASTAKT_BIN/checkpoint" 7 "${events[@]}"
"$FASTAKT_BIN/checkpoint" 21 build/r3/ev/n{50,100,200,500}.bin
"$FASTAKT_BIN/bench_compare" 21 build/r3/ev/n{50,100,200}.bin
```

## Final engine selection

The [root results table](../README.md#results-against-unmodified-fastjet-360) uses a fresh run of the final dispatcher. The table above records the earlier Round 4 experiment. Both report complete runs, without picking the fastest time from different builds.

Two exploratory eight-thread runs ([first](results/final/selection.txt), [repeat](results/final/selection_repeat.txt)) rotated the three CPU builds over 30 rounds of 8,000 events per case. These runs checked jet counts and helped select the small-event paths. The [paired test before the final change](results/final/before_selection.txt) found that at N = 100 and R = 0.4 the Round 3 SIMD reduction still lagged Round 2. The final code keeps the direct scan through 64 particles and uses Round 2’s per-lane minimum for binned events at 65–128 particles and R ≤ 0.5. It retains the vector reduction for larger batches of particles and wider jets. The 128 and 0.5 cutoffs interpolate between tested cases. The [dense boundary check](results/final/boundaries.txt) tests correctness around the size cutoffs.

The following two 21-round runs compare the final CPU path with [Round 2](results/final/repeat.txt) and the [Round 3 snapshot](results/final/repeat_checkpoint.txt). Each column uses its own paired timings on eight threads. Values below 1× are measured slowdowns. Even identical clustering paths can have different timings in separate builds.

| Particles | R | CPU vs Round 2 | CPU vs Round 3 |
|---:|---:|---:|---:|
| 50 | 0.4 | 1.138× | 0.982× |
| 50 | 0.8 | 1.080× | 1.006× |
| 100 | 0.4 | 1.011× | 0.968× |
| 100 | 0.8 | 1.012× | 1.001× |
| 200 | 0.4 | 0.990× | 0.997× |
| 200 | 0.8 | 1.024× | 1.029× |
| 500 | 0.4 | 1.016× | 0.997× |
| 500 | 0.8 | 1.084× | 1.136× |

At N = 200 and R = 0.8, the seven-round run measured 0.871× against Round 2 and the longer repeat measured 1.024×. The repeat still showed a 1.0% throughput loss against Round 2 at N = 200 and R = 0.4 and a 3.2% loss against Round 3 at N = 100 and R = 0.4. The dispatcher does not guarantee a win for every size.

To reproduce the small-event runs, use the commands above with 21 rounds and the four inputs for N = 50, 100, 200 and 500. The Round 3 comparison requires the pre-Round 4 snapshot. The [full comparison against FastJet and Round 2](results/final/compare.txt) does not require that snapshot.
