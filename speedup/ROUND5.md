# Round 5 · Dense anti-kt events

**A further 3× is reproducible for a single dense core.** On the independent [dense inputs](results/round5/dense.txt), the CPU engine gained 4.18× to 33.08× over the published Round 4 dispatcher. These synthetic events concentrate thousands of particles in a small angular region. On the [14 standard workloads](results/round5/compare.txt), the geometric mean gain was 1.014× and the median was 0.994×. The dense numbers should only be used for similar input distributions.

## Dense inputs

The table shows median wall-clock microseconds per event on eight threads. Each case uses 16 events and six rounds after validation, rotating the three methods through every timing position twice. The comparison uses the [same harness](src/bench_compare.cc), FastJet 3.6.0 release (`5cf898d4`), compiler flags (`-O3 -march=native -DNDEBUG`), GCC 13.3 and i3-10100F as [Round 4](ROUND4.md). All compared methods saw the same four-vectors. FastJet used prebuilt PseudoJets and its Best strategy. The raw CPU engines produced momenta and constituent labels.

| Particles | R | FastJet (µs) | Round 4 (µs) | Round 5 (µs) | vs Round 4 | vs FastJet |
|---:|---:|---:|---:|---:|---:|---:|
| 2,500 | 0.4 | 2,416.7 | 1,010.2 | 241.9 | 4.18× | 9.99× |
| 2,500 | 0.8 | 2,049.7 | 1,284.8 | 221.3 | 5.81× | 9.26× |
| 5,000 | 0.4 | 6,542.3 | 5,771.0 | 677.7 | 8.52× | 9.65× |
| 5,000 | 0.8 | 6,597.0 | 6,558.8 | 735.9 | 8.91× | 8.96× |
| 10,000 | 0.4 | 16,024.3 | 76,273.0 | 2,305.4 | 33.08× | 6.95× |
| 10,000 | 0.8 | 17,202.7 | 80,056.9 | 3,007.0 | 26.62× | 5.72× |

Three costs in [the CPU engine](src/fastakt5.hh) explain the difference.

1. **Initial bounds.** In a narrow core, the ordinary R-sized tiles cover much of the event. Finer tiles now provide initial lower bounds for narrow events of at least 2,048 particles. Any particle outside the adjacent cells is at least one cell width away along one axis. The bound is capped accordingly. The engine restores the regular tiles before any exact search or merge.
2. **Repeated searches.** As the seed absorbs nearby particles, the remaining neighbors form a ring. Estimating occupancy from the area of a disc often gave an empty shortlist. For at least 128 vectors of eight candidates, the code now counts actual distances to choose a radius. The existing displacement and harder-jet checks still certify each use. A failed certificate still triggers a full search.
3. **Large neighborhoods.** The previous 8,128-entry cutoff sent large scans through a scalar search and disabled shortlist construction. The buffers now grow with the event, including overflow and padding. This accounts for the unusually large gain at 10,000 particles.

## Standard workloads and GPU

The seven-round standard comparison used eight CPU threads, pinned-memory transfers and the existing CPU/GPU split. The respective CPU, GPU and hybrid geometric means against unmodified FastJet were **4.77×, 3.54× and 7.05×**. Compared with Round 4 they were **1.014×, 0.996× and 0.992×**. The CUDA kernels were unchanged. Timing variation includes a 1.382× CPU outlier at N = 50 and R = 0.4 where the raw engine path is unchanged. The largest measured CPU slowdown was 0.948× at N = 200 and R = 0.4.

A [separate seven-round run](results/round5/dense_gpu.txt) included the GTX 960 and transfers in both directions. For these batches of 16 dense events the GPU alone achieved 0.263–0.538× stock FastJet, and sending six events to the GPU and ten to the CPU achieved 0.302–0.560×. CPU-only execution was fastest. Neither the GPU nor hybrid measurements include N = 10,000 because the kernel limit is 6,000 particles. The two GPU columns compare identical kernels, so differences between them cannot be attributed to this CPU change.

## Repeated API calls

The [batch API](plugin/AntiKtPlugin.cc) now keeps scratch buffers per worker and reuses the OpenMP team when built by the supplied script. It retains the standard thread implementation in builds without OpenMP. Scratch space remains allocated up to the worker's high-water mark. When there are fewer than four events per requested thread, each event is scheduled separately, avoiding a single work unit for a batch of eight.

The [PseudoJet benchmark](results/round5/stream.txt) used 15 rotated rounds with both APIs asked for eight threads, copied inputs, all jets retained and output destruction included. The previous implementation assigned eight events to one worker when the batch contained exactly eight events. Its underutilization is part of the API measurement. Stock FastJet used an eight-thread OpenMP loop. Both API versions were checked for exact constituent and four-vector agreement before timing.

Across 40 cases the geometric mean gain over the previous API was 1.345×. At eight events of 500 particles and R = 0.8, time fell from 130.80 to 44.17 µs per event (2.96×). Thread scheduling can outweigh the benefit on short inputs. At eight events of 50 particles and R = 0.8, throughput fell to 0.888×.

## Validation

- Every benchmark input was checked against stock FastJet before timing. All dense and standard CPU rows had identical constituent sets and zero maximum momentum component error relative to jet energy. The limit is 2.2e-16.
- [Direct validation](results/round5/) matched 1,651,700 jets bit for bit in 25,158 comparisons across five validators. The [GPU validator](results/round5/verify_gpu.txt) used CPU fallback on 256 events. The benchmark rejects GPU fallback.
- [Stress testing](results/round5/verify_stress.txt) compared 451,224 events with the single-event CPU engine with no differences. All [2,016 original boundary comparisons](results/round5/boundaries.txt) and [48 added cases](results/round5/edges.txt) passed.
- [Stock FastJet](results/round5/ctest.txt) and the [plugin](results/round5/plugin.txt) each passed five CTest cases. All 88 regression checks passed. Four of 7,760 plugin histories differed in the ordering of exactly equal distances.

## Reproduction

Use the stock build, event files and CUDA dependencies from [Round 3](ROUND3.md#reproduction). The comparison baseline is the published Round 4 dispatcher at `593ebe4f`. The dense events have independent uniform rapidity and azimuth offsets in ±0.2 around a single center. The center varies by event. Transverse momenta are 0.2 plus an exponential draw with unit mean. The [generator](make_dense.py) defaults to seed 80317 plus the particle count. Tuning used a different seed and a fixed center.

```bash
set -eo pipefail
mkdir -p build/r5/old
git archive 593ebe4f speedup | tar -x -C build/r5/old
export FASTJET_SOURCE=$PWD/build/r3/fj FASTJET_BUILD=$PWD/build/r3/release
export FASTJET_DATA=$PWD/build/validation/data FASTAKT_BIN=$PWD/build/r5/bin
export FASTAKT_PREVIOUS_GPU=$PWD/build/r5/old/speedup/src
export FASTAKT_PREVIOUS=$FASTAKT_PREVIOUS_GPU/fastakt.hh
export OMP_PROC_BIND=true OMP_PLACES=threads OMP_WAIT_POLICY=PASSIVE OMP_DYNAMIC=false
bash speedup/build.sh
ctest --test-dir "$FASTJET_BUILD" --output-on-failure
bash speedup/plugin/run_tests.sh
for test in verify_single verify_batch2 verify_batch3 verify_batch3_single verify_gpu; do
  "$FASTAKT_BIN/$test" build/speedup/ev/n 256 all
done
for i in {0..5}; do "$FASTAKT_BIN/verify_stress" "$i" "$((31000+i))" 35; done
python3 speedup/make_dense.py build/r5/holdout 2500 5000 10000
python3 speedup/make_dense.py build/r5/edges --events 4 2047 2048 2049 8127 8128 8129
flags=(-O3 -std=c++17 -march=native -DNDEBUG -I"$FASTJET_BUILD/include" -I"$FASTJET_SOURCE/include")
libs=(-L"$FASTJET_BUILD/src" -lfastjet -Wl,-rpath,"$FASTJET_BUILD/src")
g++ "${flags[@]}" -fopenmp -DPREVIOUS="\"$FASTAKT_PREVIOUS\"" speedup/src/bench_compare.cc "${libs[@]}" -o build/r5/densebench
g++ "${flags[@]}" -fopenmp speedup/src/bench_compare.cc "${libs[@]}" -o build/r5/edgebench
build/r5/edgebench 1 build/r5/edges/*.bin
python3 speedup/check_boundaries.py build/r5/edgebench
"$FASTAKT_BIN/bench_compare" 7 build/r3/ev/n{50,100,200,500,1000,2000,5000}.bin
build/r5/densebench 6 build/r5/holdout/core{2500,5000,10000}.bin
"$FASTAKT_BIN/bench_compare" 7 build/r5/holdout/core{2500,5000}.bin
```

The [short-batch harness](plugin/test/bench_stream.cc) uses unbound workers to avoid passing the main OpenMP thread's CPU affinity to the old implementation's newly created threads. The older library has separate C++ namespaces to isolate the two implementations.

```bash
export OMP_PROC_BIND=false
g++ "${flags[@]}" -fPIC -shared -Dfastakt=previous -Dfakt=prior_fakt -Dfakt5=prior_fakt5 \
  -Dfaktc=prior_faktc -Dfaktd=prior_faktd -o build/r5/libprevious.so \
  build/r5/old/speedup/plugin/AntiKtPlugin.cc "${libs[@]}" -pthread
g++ "${flags[@]}" -fopenmp speedup/plugin/test/bench_stream.cc \
  -L"$FASTAKT_BIN" -Wl,-rpath,"$FASTAKT_BIN" -lfastakt \
  -Lbuild/r5 -Wl,-rpath,"$PWD/build/r5" -lprevious "${libs[@]}" -o build/r5/bench
build/r5/bench build/r3/ev/n{50,100,200,500}.bin
```
