# fastjet-antikt-hpc

Faster engines for anti-k<sub>t</sub> jet clustering, built on [FastJet](https://gitlab.com/fastjet/fastjet): AVX2, multithreading and CUDA, with a FastJet plugin and a batch function that takes and returns `PseudoJet`s. All added code is in [`speedup/`](speedup); FastJet's own source code is unchanged.

FastJet is written by Matteo Cacciari, Gavin P. Salam and Gregory Soyez. This repository contains FastJet's history up to `master` just after release 3.6.0 (3.6.1-devel, same clustering code as 3.6.0). It is not affiliated with or endorsed by the FastJet authors. FastJet's original README is in [README-FastJet.md](README-FastJet.md).

## Results

Median time in µs per event on an i3-10100F (4 cores, 8 threads) and a GTX 960, for simulated LHC events with N particles.

| N | R | FastJet, 8 threads | This code, 8 threads | Gain, 8 vs 8 threads | GPU | CPU + GPU |
|--:|--:|--:|--:|--:|--:|--:|
| 50 | 0.4 | 4.39 | 0.487 | **9.0×** | 0.627 | 0.321 |
| 50 | 0.8 | 4.85 | 0.513 | **9.5×** | 0.763 | 0.363 |
| 100 | 0.4 | 8.32 | 1.17 | **7.1×** | 1.37 | 0.765 |
| 100 | 0.8 | 9.6 | 1.38 | **7.0×** | 1.65 | 0.846 |
| 200 | 0.4 | 18 | 3.44 | **5.2×** | 3.74 | 2.16 |
| 200 | 0.8 | 19.8 | 4.22 | **4.7×** | 4.61 | 2.57 |
| 500 | 0.4 | 49.9 | 12.6 | **4.0×** | 16.1 | 8.71 |
| 500 | 0.8 | 54.6 | 15.5 | **3.5×** | 21.4 | 11.3 |
| 1000 | 0.4 | 107 | 30.3 | **3.5×** | 39.1 | 22.4 |
| 1000 | 0.8 | 116 | 37.9 | **3.1×** | 52.1 | 29.3 |
| 2000 | 0.4 | 241 | 71.8 | **3.4×** | 88 | 69.9 |
| 2000 | 0.8 | 278 | 93.8 | **3.0×** | 129 | 88.8 |
| 5000 | 0.4 | 862 | 278 | **3.1×** | 319 | 216 |
| 5000 | 0.8 | 946 | 398 | **2.4×** | 509 | 318 |

- **These are the engines alone**, from raw four-momenta to jets and constituents. The FastJet time includes its `ClusterSequence`. With `PseudoJet`s in and out, the gain on 8 threads is 1.8–2.6× for `cluster_events` when it takes over its input (1.2–1.9× when it copies it), and 1.1–1.3× for the plugin.
- **GPU** times include transfers from and to pinned host memory.
- Expect ±5–10 % noise, and other ratios on other hardware.

## Correctness

- Jet constituents are identical to FastJet's in every test, and jet momenta are bit-identical in all standard cases. For particles about 10⁻¹³ apart the last digit of a momentum can differ (at most 2.2·10⁻¹⁶ relative).
- Stress test: 974,000 random events through the CPU batch engines, no differences. The reference there is this project's single-event engine, which is in turn checked against FastJet.
- FastJet's own test programs pass with anti-k<sub>t</sub> redirected through the plugin. The plugin uses the single-event engine; the batch and GPU engines are checked by direct comparison with FastJet.

Method, all measurements and what did not work: [speedup/REPORT.md](speedup/REPORT.md) (in Norwegian).

## Build

Needs Linux, g++ with C++17, CMake, and a CPU with AVX2, FMA and BMI.

```bash
git clone --recurse-submodules https://github.com/PinnSpace/fastjet-antikt-hpc.git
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
