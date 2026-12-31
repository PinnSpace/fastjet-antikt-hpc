# fastjet-antikt-hpc

Accelerated anti-$k_t$ jet clustering with E-scheme recombination. The [engines](speedup/) use AVX2, multithreading and optional CUDA. Use the FastJet plugin for a full clustering history or the batch API for independent events.

[Run the benchmark](#run-the-benchmark) · [Build & use](#build-and-use) · [Validation](#validation) · [Benchmark data](speedup/results/round6/compare.txt)

## Results against unmodified FastJet 3.6.0

Across 14 standard cases, **eight CPU threads plus a GTX 960 delivered 6.82× the throughput of eight CPU threads running stock FastJet**. Each particle count and jet radius has equal weight in the geometric mean.

| Engine | Mean speedup | Range |
|:---|---:|---:|
| CPU · 8 threads | **4.68×** | 3.34–9.54× |
| GPU · GTX 960 | **3.64×** | 2.04–7.97× |
| Hybrid · 8 threads + GTX 960 | **6.82×** | 4.25–14.99× |

These timings cover raw four-vectors through jets and constituent labels. FastJet uses prebuilt `PseudoJet` objects and its `Best` strategy. See [Round 3](speedup/ROUND3.md) for separate plugin and batch API timings.

<details>
<summary><strong>All 14 cases and benchmark setup</strong></summary>

Times are median microseconds per event over seven rounds with rotating execution order. The machine used an Intel Core i3-10100F (4 cores, 8 threads), GCC 13.3 and `-O3 -march=native -DNDEBUG`. GPU timings include transfers in both directions. Hybrid sends 40% of events to the GPU.

| Particles | R | FastJet (µs) | CPU (µs) | CPU gain | GPU gain | Hybrid gain |
|---:|---:|---:|---:|---:|---:|---:|
| 50 | 0.4 | 5.53 | 0.60 | 9.23× | 7.97× | 14.99× |
| 50 | 0.8 | 4.43 | 0.46 | 9.54× | 5.55× | 11.78× |
| 100 | 0.4 | 8.57 | 1.19 | 7.22× | 6.07× | 11.39× |
| 100 | 0.8 | 9.53 | 1.28 | 7.42× | 5.50× | 11.24× |
| 200 | 0.4 | 17.28 | 3.40 | 5.09× | 4.25× | 6.35× |
| 200 | 0.8 | 28.80 | 7.94 | 3.62× | 5.66× | 5.99× |
| 500 | 0.4 | 47.67 | 12.06 | 3.95× | 3.14× | 6.12× |
| 500 | 0.8 | 53.83 | 15.72 | 3.42× | 2.67× | 5.48× |
| 1,000 | 0.4 | 102.97 | 27.17 | 3.79× | 2.77× | 4.86× |
| 1,000 | 0.8 | 113.10 | 31.89 | 3.55× | 2.32× | 4.96× |
| 2,000 | 0.4 | 238.61 | 60.76 | 3.93× | 2.78× | 5.86× |
| 2,000 | 0.8 | 269.79 | 79.93 | 3.38× | 2.21× | 4.78× |
| 5,000 | 0.4 | 910.33 | 266.67 | 3.41× | 2.98× | 5.63× |
| 5,000 | 0.8 | 953.08 | 285.25 | 3.34× | 2.04× | 4.25× |

[Raw timings](speedup/results/round6/compare.txt) · [CPU dispatcher](speedup/src/fastakt.hh) · [Round 4 engine selection](speedup/ROUND4.md)

</details>

## Where the latest changes help

These CPU gains use **the previous optimized version** as the baseline. They depend on the particle distribution and should be read separately from the stock FastJet comparison above.

| Workload | Comparison | CPU speedup |
|:---|:---|---:|
| Single dense core, 2,500–10,000 particles | [Round 5 vs 4](speedup/ROUND5.md) | 4.18–33.08× |
| 6,300 explicit area ghosts | [Round 6 vs 5](speedup/ROUND6.md) | 1.54× mean |
| 25,200 explicit area ghosts | [Round 6 vs 5](speedup/ROUND6.md) | 3.08× mean |

The dense-core tests use synthetic events. The fine ghost grid reached **3.42×** on [independent inputs](speedup/results/round6/fine_repeat.txt). The ghost optimization applies to the raw CPU engine and batch API. The plugin retains the full merge history.

On the standard suite, Round 5 measured 1.014× relative to Round 4 and Round 6 measured 0.978× relative to Round 5. Values below 1× indicate a slowdown.

## Validation

- [Direct comparisons](speedup/results/round6/) matched all **1,651,700 jets** across 25,158 event comparisons, with identical constituents and zero momentum error. The [GPU validator](speedup/results/round6/verify_gpu.txt) used CPU fallback for 256 events. Timed GPU runs reject fallback.
- [Random stress tests](speedup/results/round6/verify_stress.txt) found no differences in 318,880 events. A [separate ghost check](speedup/results/round6/ghost_check.txt) matched all 52,242 jets.
- [Stock FastJet](speedup/results/round6/ctest.txt) and the [plugin](speedup/results/round6/plugin.txt) each passed all five CTest cases. The plugin passed all 88 regressions. Four of 7,760 histories ordered exactly tied distances differently.

## Run the benchmark

From a full checkout of `fastakt-v2` on Linux, run one command.

```bash
./speedup/benchmark.sh
```

You need Git, CMake, g++ with OpenMP and C++17, Python 3 with pip or uv, Perl, gzip, tar, an AVX2/FMA/BMI CPU and an NVIDIA driver compatible with CUDA 12.8. Use a checkout path without spaces or apostrophes. The first run downloads the validation data, SISCone and CUDA libraries into the checkout. No system CUDA toolkit is required.

The script builds stock FastJet 3.6.0 and the optimized engines with `-O3 -march=native`. It detects the CUDA device automatically (`compute_75` on an RTX 2080). It runs CTest, plugin regressions and six stress shapes before timing the 14 standard cases over seven rounds. Each method must match FastJet's constituents and momenta within 2.2e-16 relative to jet energy, and GPU fallback stops the run.

**Read the two columns separately.** The first compares each engine with eight-thread FastJet on this PC. The second compares its throughput with the same engine on the [i3-10100F and GTX 960](speedup/results/round6/compare.txt). A ratio above 1 means faster. The script warns if generated inputs differ from the recorded hashes.

Results and a compressed archive go under `build/portable/results/`. The archive includes `summary.txt`, per-case `comparison.csv`, raw timings, hardware details, input hashes and test logs. Keep the machine idle for the timing run.

## Build and use

Requires Linux, `g++` (C++17), CMake, and a CPU with AVX2, FMA and BMI (CUDA/NVRTC optional).

```bash
git clone --branch fastakt-v2 --recurse-submodules https://github.com/PinnSpace/fastjet-antikt-hpc.git
cd fastjet-antikt-hpc
cmake -S . -B build/baseline -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-march=native -DFASTJET_ENABLE_ALLCXXPLUGINS=ON
cmake --build build/baseline -j4
bash speedup/build.sh

# Quick self-contained stress check (shape, seed, seconds)
build/speedup/bin/verify_stress 0 1 10
```

```cpp
#include "fastakt/AntiKtPlugin.hh"   // in speedup/plugin

// Drop-in FastJet plugin
fastakt::AntiKtPlugin plugin(0.4);
fastjet::ClusterSequence cs(particles, fastjet::JetDefinition(&plugin));

// Batched multi-event clustering (R = 0.4, ptmin = 5, 8 threads)
auto result = fastakt::cluster_events(std::move(events), 0.4, 5.0, 8);
```

`cluster_events` preserves constituents, `user_index` and `user_info` (use the plugin for areas/substructure). Only anti-$k_t$ with the E-scheme is accelerated.

---

## License and citation

FastJet was written by Matteo Cacciari, Gavin P. Salam and Gregory Soyez. This independent project leaves FastJet’s source unchanged. The repository includes 3.6.1-devel, while the benchmarks use the unmodified 3.6.0 release. See the [original README](README-FastJet.md) and [upstream project](https://gitlab.com/fastjet/fastjet).

FastJet is distributed under the **GNU GPL v2 or later** ([`COPYING`](COPYING)). All code in `speedup/` is released under the same terms. If you use this in scientific work, please cite FastJet: [arXiv:1111.6097](https://arxiv.org/abs/1111.6097) and [hep-ph/0512210](https://arxiv.org/abs/hep-ph/0512210).
