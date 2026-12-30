# fastjet-antikt-hpc

Faster, bit-identical engines for **anti-$k_t$** jet clustering (E-scheme), built on top of unmodified [FastJet 3.6.0](https://gitlab.com/fastjet/fastjet) (`3.6.1-devel`, same clustering code as `3.6.0`). All added code lives in [`speedup/`](speedup); FastJet's own source code is untouched.

> **Headline results vs. unmodified FastJet 3.6.0 (`Best` strategy, `-O3 -march=native`, 8 CPU threads):**
> - **CPU only (8T vs 8T):** **`4.64×`** geometric mean (`3.3× – 9.5×`)
> - **GPU only (GTX 960, incl. PCIe transfers):** **`3.46×`** geometric mean (`2.0× – 5.7×`)
> - **Hybrid (CPU 8T + GTX 960):** **`6.88×`** geometric mean (`4.2× – 11.4×`)
> - **Correctness:** **`1,651,700` jets bit-for-bit identical** (`0` momentum error), `447,040` stress events with `0` mismatches, all FastJet CTest + `88` regression checks pass.

*FastJet is written by Matteo Cacciari, Gavin P. Salam and Gregory Soyez. This repository is not affiliated with or endorsed by the FastJet authors. FastJet's original README is in [`README-FastJet.md`](README-FastJet.md).*

---

## Benchmarks vs. Unmodified FastJet 3.6.0

Median time in microseconds per event (7 rotated rounds) on an **Intel Core i3-10100F** (4 cores / 8 threads, GCC 13.3, `-O3 -march=native -DNDEBUG`) and an **NVIDIA GTX 960** (including host↔device pinned transfers). All speedups are measured against the same 8-thread unmodified FastJet 3.6.0 reference.

| Particles ($N$) | $R$ | FastJet 8T (µs) | Our CPU 8T (µs) | **CPU 8T vs 8T** | **GPU (GTX 960)** | **Hybrid (CPU+GPU)** |
|---:|---:|---:|---:|---:|---:|---:|
| 50 | 0.4 | 3.98 | 0.44 | **9.0×** | 5.7× | **11.3×** |
| 50 | 0.8 | 4.39 | 0.46 | **9.5×** | 5.5× | **11.4×** |
| 100 | 0.4 | 8.27 | 1.17 | **7.1×** | 5.7× | **10.7×** |
| 100 | 0.8 | 9.59 | 1.30 | **7.3×** | 5.0× | **10.9×** |
| 200 | 0.4 | 17.01 | 3.39 | **5.0×** | 4.4× | **7.6×** |
| 200 | 0.8 | 22.27 | 6.70 | **3.3×** | 4.3× | **7.3×** |
| 500 | 0.4 | 47.80 | 12.18 | **3.9×** | 3.1× | **5.9×** |
| 500 | 0.8 | 53.40 | 15.06 | **3.5×** | 2.6× | **5.4×** |
| 1,000 | 0.4 | 114.22 | 27.18 | **4.2×** | 3.1× | **6.4×** |
| 1,000 | 0.8 | 112.49 | 31.95 | **3.5×** | 2.3× | **4.9×** |
| 2,000 | 0.4 | 231.77 | 61.15 | **3.8×** | 2.7× | **5.7×** |
| 2,000 | 0.8 | 268.32 | 80.73 | **3.3×** | 2.2× | **4.8×** |
| 5,000 | 0.4 | 892.64 | 264.09 | **3.4×** | 2.9× | **5.5×** |
| 5,000 | 0.8 | 943.65 | 286.78 | **3.3×** | 2.0× | **4.2×** |
| **Geomean (14 cases)** | — | — | — | **4.64×** | **3.46×** | **6.88×** |

- **Scope:** Engine timings take raw 4-vectors to jets + constituents; FastJet's time uses prebuilt `PseudoJet`s and its `ClusterSequence`. Through the `PseudoJet` wrapper API, see [`speedup/ROUND3.md`](speedup/ROUND3.md) for separate plugin and batch timings.
- **Full reports & raw data:** [`speedup/ROUND4.md`](speedup/ROUND4.md) · [`speedup/ROUND3.md`](speedup/ROUND3.md) · [`speedup/results/final/compare.txt`](speedup/results/final/compare.txt)

<details>
<summary><strong>Dispatcher & engine details</strong></summary>

For $R \in \{0.4, 0.8\}$, batches of $\ge 4$ events use cross-event AVX2 SIMD through 300 particles (direct scan $\le 64$, binned search above). Smaller batches and medium events use the interleaved engine while $N \le 2{,}000$ and $N R^2 < 700$; larger or denser events use the Round 4 single-event engine with certified neighbor shortlists (which delivered **+45.7%** higher CPU throughput at $N=5{,}000, R=0.8$ over Round 2). See [`speedup/src/fastakt.hh`](speedup/src/fastakt.hh).

</details>

---

## Validation

- **Direct bit-for-bit check:** `1,651,700` jets across `25,158` event comparisons matched FastJet's constituents and all four momentum components bit-for-bit (`0` relative error, [`speedup/results/final/`](speedup/results/final/)).
- **Stress & boundary tests:** `447,040` random stress events (`0` mismatches) + `2,016` dense/rotated boundary cases matched FastJet.
- **FastJet test suite:** Stock FastJet and the drop-in plugin each pass all `5/5` CTest suites and `88/88` regression checks.

---

## Build & Use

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

## License & Citation

FastJet is distributed under the **GNU GPL v2 or later** ([`COPYING`](COPYING)); all code in `speedup/` is released under the same terms. If you use this in scientific work, please cite FastJet: [arXiv:1111.6097](https://arxiv.org/abs/1111.6097) and [hep-ph/0512210](https://arxiv.org/abs/hep-ph/0512210).
