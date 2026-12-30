# fastjet-antikt-hpc

Faster engines for anti-k<sub>t</sub> jet clustering, built on [FastJet](https://gitlab.com/fastjet/fastjet): AVX2, multithreading and CUDA, with a FastJet plugin and a batch function that takes and returns `PseudoJet`s. All added code is in [`speedup/`](speedup); FastJet's own source code is unchanged.

FastJet is written by Matteo Cacciari, Gavin P. Salam and Gregory Soyez. This repository contains FastJet's history up to `master` just after release 3.6.0 (3.6.1-devel, same clustering code as 3.6.0). It is not affiliated with or endorsed by the FastJet authors. FastJet's original README is in [README-FastJet.md](README-FastJet.md).

## Results against unmodified FastJet 3.6.0

Across 14 combinations of event size and radius, the geometric mean speedups were **4.64× on eight CPU threads**, **3.46× on the GPU** and **6.88× on CPU and GPU together**. Each case has equal weight.

Each time is the median in microseconds per event over seven rounds, with the timing order rotated each round. All speedups use the same eight-thread FastJet reference. See the [raw measurements](speedup/results/final/compare.txt) and [Round 4 report](speedup/ROUND4.md) for the benchmark method and comparisons with earlier engines.

| Particles | R | FastJet 8T (µs) | CPU 8T (µs) | CPU gain | GPU (µs) | GPU gain | Hybrid (µs) | Hybrid gain |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 0.4 | 3.9769 | 0.4414 | 9.009× | 0.6998 | 5.683× | 0.3511 | 11.327× |
| 50 | 0.8 | 4.3883 | 0.4605 | 9.529× | 0.7934 | 5.531× | 0.3843 | 11.419× |
| 100 | 0.4 | 8.2707 | 1.1675 | 7.084× | 1.4472 | 5.715× | 0.7722 | 10.710× |
| 100 | 0.8 | 9.5855 | 1.3046 | 7.347× | 1.9114 | 5.015× | 0.8786 | 10.909× |
| 200 | 0.4 | 17.0073 | 3.3938 | 5.011× | 3.8618 | 4.404× | 2.2279 | 7.634× |
| 200 | 0.8 | 22.2660 | 6.6967 | 3.325× | 5.1970 | 4.284× | 3.0695 | 7.254× |
| 500 | 0.4 | 47.7969 | 12.1827 | 3.923× | 15.1990 | 3.145× | 8.0957 | 5.904× |
| 500 | 0.8 | 53.3982 | 15.0559 | 3.547× | 20.4600 | 2.610× | 9.8508 | 5.421× |
| 1000 | 0.4 | 114.2169 | 27.1813 | 4.202× | 37.0342 | 3.084× | 17.8363 | 6.404× |
| 1000 | 0.8 | 112.4949 | 31.9534 | 3.521× | 48.5829 | 2.316× | 22.8367 | 4.926× |
| 2000 | 0.4 | 231.7699 | 61.1465 | 3.790× | 85.6231 | 2.707× | 40.6865 | 5.696× |
| 2000 | 0.8 | 268.3152 | 80.7307 | 3.324× | 121.9387 | 2.200× | 56.2192 | 4.773× |
| 5000 | 0.4 | 892.6423 | 264.0888 | 3.380× | 304.8861 | 2.928× | 162.3332 | 5.499× |
| 5000 | 0.8 | 943.6516 | 286.7847 | 3.290× | 468.5511 | 2.014× | 223.0448 | 4.231× |

The reference uses FastJet 3.6.0 (`5cf898d4`) with its Best strategy and prebuilt PseudoJets. Both CPU builds use GCC 13.3 and `-O3 -march=native -DNDEBUG` on a Core i3-10100F. GPU times include both transfers to and from pinned host memory. The hybrid run assigns 40% of events to a GTX 960 and the rest to eight CPU threads. The optimized engines take raw four-vectors. See [Round 3](speedup/ROUND3.md) for separate plugin and batch API timings.

### Which CPU engine runs?

For the two radii above, batches of at least four events use Round 3 SIMD through 300 particles, with a direct scan through 64 and a binned search above that. For 65–128 particles at R ≤ 0.5, the binned search uses Round 2’s per-lane minimum. Other sizes use Round 3’s SIMD reduction. Smaller batches and medium events use the interleaved engine while N ≤ 2,000 and N × R² < 700. Larger or denser events use the Round 4 single-event engine, which caches nearby candidates when the density warrants it. The [dispatcher](speedup/src/fastakt.hh) uses the largest event in each batch.

At 5,000 particles and R = 0.8, [Round 4](speedup/ROUND4.md) measured **45.8% higher CPU throughput** than the already optimized Round 2 code (`1947d870`). The fresh run measured **1.457×** against Round 2 and **3.290×** against stock FastJet. See the [21-round small-event comparisons](speedup/ROUND4.md#final-engine-selection) for the remaining variation against Rounds 2 and 3.

### Validation

- All timed workloads passed the constituent and four-momentum checks against FastJet before timing. The maximum component error relative to jet energy was zero, within the 2.2e-16 limit. No timed GPU workload required CPU fallback.
- The [five direct validators](speedup/results/final/) matched all constituents and all four momentum components bit for bit across 1,651,700 jets in 25,158 event comparisons. The [GPU validator](speedup/results/final/verify_gpu.txt) used CPU fallback for 256 events.
- [Stress testing](speedup/results/final/verify_stress.txt) found no differences across 447,040 random events compared with the single-event CPU engine. All [2,016 dense boundary comparisons](speedup/results/final/boundaries.txt) matched FastJet, including rotated copies of small events.
- [Stock FastJet](speedup/results/final/ctest.txt) and the [plugin](speedup/results/final/plugin.txt) each passed all five CTest cases. The plugin passed all 88 regression checks. Four of 7,760 clusterings ordered exactly tied distances differently.

## Build

Needs Linux, g++ with C++17, CMake, and a CPU with AVX2, FMA and BMI.

```bash
git clone --branch fastakt-v2 --recurse-submodules https://github.com/PinnSpace/fastjet-antikt-hpc.git
cd fastjet-antikt-hpc
cmake -S . -B build/baseline -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-march=native -DFASTJET_ENABLE_ALLCXXPLUGINS=ON
cmake --build build/baseline -j4
bash speedup/build.sh
```

The programs and `libfastakt.so` end up in `build/speedup/bin`. The GPU part is skipped unless NVRTC is installed; see the comment in [`speedup/build.sh`](speedup/build.sh).

A quick check that needs no input data (event shape, seed, seconds):

```bash
build/speedup/bin/verify_stress 0 1 10
```

The benchmarks and `speedup/plugin/run_tests.sh` also need event files, made by `make_events` from the FastJet validation data.

## Use

```cpp
#include "fastakt/AntiKtPlugin.hh"   // in speedup/plugin

// as a FastJet plugin
fastakt::AntiKtPlugin plugin(0.4);
fastjet::ClusterSequence cs(particles, fastjet::JetDefinition(&plugin));

// many events at once: R = 0.4, ptmin = 5, 8 threads
std::vector<fastakt::EventJets> result = fastakt::cluster_events(std::move(events), 0.4, 5.0, 8);
```

The jets from `cluster_events` keep their constituents with `user_index` and `user_info`, but have no `ClusterSequence`; use the plugin for areas and substructure. Only anti-k<sub>t</sub> with the E-scheme is accelerated.

## License and citation

FastJet is distributed under the GNU GPL, version 2 or later; see [COPYING](COPYING). The code in `speedup/` is released under the same terms. If you use this in scientific work, cite FastJet: [arXiv:1111.6097](https://arxiv.org/abs/1111.6097) and [hep-ph/0512210](https://arxiv.org/abs/hep-ph/0512210).
