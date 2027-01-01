# fastjet-antikt-hpc

Accelerated anti-$k_t$ jet clustering with E-scheme recombination. The [engines](speedup/) use AVX2, multithreading and optional CUDA. Use the FastJet plugin for a full clustering history or the batch API for independent events.

## Benchmarks

**Anti-kt clustering up to 6.8× faster on average than FastJet 3.6.0, with identical jets.** Both sides use eight CPU threads.

| Engine | i7-9700K + RTX 2080 | i3-10100F + GTX 960 |
|:---|---:|---:|
| Stock FastJet | 1.00× | 1.00× |
| CPU | **5.11×** (2.99–10.90×) | **4.68×** (3.34–9.54×) |
| GPU | **3.46×** (2.91–4.47×) | **3.64×** (2.04–7.97×) |
| Hybrid, CPU + GPU | **5.60×** (4.56–7.84×) | **6.82×** (4.25–14.99×) |

Geometric mean over 14 cases (50–5,000 particles, R = 0.4 and 0.8), with the range in parentheses. Each column is relative to FastJet on that same machine.

The RTX 2080 machine is 1.6–2.1× faster engine for engine. Its gains look smaller because stock FastJet also runs 1.96× faster there. On that machine CPU alone is fastest up to 100 particles, and hybrid from 500 up.

<details>
<summary><strong>All 14 cases: i7-9700K + RTX 2080</strong></summary>

| Particles | R | FastJet (µs) | CPU (µs) | CPU gain | GPU gain | Hybrid gain |
|---:|---:|---:|---:|---:|---:|---:|
| 50 | 0.4 | 2.37 | 0.22 | 10.56× | 3.36× | 6.12× |
| 50 | 0.8 | 2.61 | 0.24 | 10.90× | 3.92× | 7.13× |
| 100 | 0.4 | 5.07 | 0.58 | 8.80× | 3.51× | 6.19× |
| 100 | 0.8 | 5.97 | 0.63 | 9.45× | 4.47× | 7.84× |
| 200 | 0.4 | 10.42 | 1.65 | 6.33× | 3.57× | 6.14× |
| 200 | 0.8 | 11.02 | 1.85 | 5.96× | 4.06× | 6.84× |
| 500 | 0.4 | 27.23 | 6.20 | 4.39× | 3.00× | 4.75× |
| 500 | 0.8 | 29.58 | 7.39 | 4.00× | 3.16× | 4.85× |
| 1,000 | 0.4 | 57.44 | 15.53 | 3.70× | 3.22× | 5.00× |
| 1,000 | 0.8 | 61.15 | 17.49 | 3.50× | 3.07× | 4.79× |
| 2,000 | 0.4 | 119.70 | 33.96 | 3.52× | 3.25× | 5.09× |
| 2,000 | 0.8 | 130.56 | 43.54 | 3.00× | 2.91× | 4.56× |
| 5,000 | 0.4 | 353.08 | 111.87 | 3.16× | 3.98× | 5.23× |
| 5,000 | 0.8 | 402.48 | 134.67 | 2.99× | 3.32× | 4.95× |

[Raw timings](speedup/results/rtx2080/compare.txt) · [Comparison with the GTX 960 machine](speedup/results/rtx2080/comparison.csv) · [Hardware details](speedup/results/rtx2080/machine.txt)

</details>

<details>
<summary><strong>All 14 cases: i3-10100F + GTX 960</strong></summary>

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

<details>
<summary><strong>How it was measured</strong></summary>

- Times are median microseconds per event over seven rounds with rotating execution order.
- Both machines ran the same inputs, with GCC 13.3 and `-O3 -march=native -DNDEBUG`. The i7-9700K has 8 cores and 8 threads, the i3-10100F has 4 cores and 8 threads.
- Timings cover raw four-vectors through jets and constituent labels. FastJet uses prebuilt `PseudoJet` objects and its `Best` strategy.
- GPU timings include transfers in both directions. Hybrid always sends 40% of events to the GPU, a share that has not been tuned for the RTX 2080.
- See [Round 3](speedup/ROUND3.md) for separate plugin and batch API timings.

</details>

Separate CPU tests cover [dense events](speedup/ROUND5.md) and [explicit area ghosts](speedup/ROUND6.md).

**Validation:** all 1,651,700 compared jets matched FastJet, with identical constituents and zero momentum error. Four of 7,760 plugin histories ordered exactly tied distances differently. [Validation logs](speedup/results/round6/)

## Run the benchmark

```bash
./speedup/benchmark.sh
```

Run it from a full Linux checkout, in a path without spaces or apostrophes, on an otherwise idle machine. You need Git, CMake, g++ with OpenMP and C++17, Python 3 with pip or uv, Perl, an AVX2/FMA/BMI CPU and an NVIDIA driver compatible with CUDA 12.8. No CUDA toolkit is required. The first run downloads its dependencies into the checkout.

The script builds stock FastJet 3.6.0 and the engines, runs the tests, then times the 14 cases. It writes a summary and an archive to `build/portable/results/`, comparing your machine with the GTX 960 one.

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
