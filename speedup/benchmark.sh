#!/usr/bin/env bash
# Run from any directory in a full Linux checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
export LC_ALL=C
die() { echo "$*" >&2; exit 1; }
for tool in git cmake ctest g++ python3 perl tar gzip sha256sum cmp nvidia-smi; do
  command -v "$tool" >/dev/null || die "Missing dependency: $tool"
done
[[ $PWD != *[[:space:]]* && $PWD != *"'"* ]] || die "Use a checkout path without spaces or apostrophes."
grep -qw avx2 /proc/cpuinfo || die "AVX2 required"
nvidia-smi -L
root=$PWD/build/portable
export FASTJET_SOURCE=$root/fj FASTJET_BUILD=$root/release FASTAKT_BIN=$root/bin
export FASTJET_DATA=$PWD/build/validation/data FASTAKT_EVENTS=$root/events
release=5cf898d404a26e13c71ef7d5ffa2ed4322011242
data=938d3036ff470a4c1aa78a8dd91d93a63bdec35a
mkdir -p "$FASTJET_SOURCE" "$FASTAKT_EVENTS" "$root/results"
out=$(mktemp -d "$root/results/$(date -u +%Y%m%d-%H%M%S)-XXXX")
echo "Results directory: $out"
trap 'echo "Benchmark failed at line $LINENO. Logs: $out" >&2' ERR
git cat-file -e "$release^{commit}" || die "Full history required. Run git fetch --unshallow."
if [[ ! -f "$root/stock-built" ]]; then
  echo "Building stock FastJet 3.6.0"
  sub=plugins/SISCone/siscone
  git submodule update --init --recursive -- "$sub"
  git archive "$release" | tar -x -C "$FASTJET_SOURCE"
  git -C "$sub" archive "$(git rev-parse "$release:$sub")" | tar -x -C "$FASTJET_SOURCE/$sub"
  cmake -S "$FASTJET_SOURCE" -B "$FASTJET_BUILD" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_FLAGS=-march=native -DFASTJET_ENABLE_ALLCXXPLUGINS=ON >"$out/cmake.log" 2>&1
  cmake --build "$FASTJET_BUILD" -j4 >"$out/stock.log" 2>&1
  touch "$root/stock-built"
fi

if [[ ! -d "$FASTJET_DATA/.git" ]]; then
  git clone https://gitlab.com/fastjet/fastjet-validation/data.git "$FASTJET_DATA"
  git -C "$FASTJET_DATA" checkout --detach "$data"
fi
[[ $(git -C "$FASTJET_DATA" rev-parse HEAD) == "$data" ]] || die "Expected validation data commit $data"
cuda=$PWD/build/speedup/cuda
if [[ ! -f "$cuda/nvidia/cuda_nvrtc/lib/libnvrtc.so.12" || ! -f "$cuda/nvidia/cuda_runtime/include/cuda.h" ]]; then
  if command -v uv >/dev/null; then installer=(uv pip); else installer=(python3 -m pip); fi
  "${installer[@]}" install --target "$cuda" nvidia-cuda-nvrtc-cu12==12.8.93 nvidia-cuda-runtime-cu12==12.8.90
fi
unset GPUWID GPUWPB GPUOPT GPUREGS GPUTILES
export OMP_DYNAMIC=false OMP_WAIT_POLICY=PASSIVE
{
  git rev-parse HEAD
  git status --porcelain --untracked-files=no
  lscpu
  g++ --version
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
  echo "FastJet $release, -O3 -march=native -DNDEBUG, 8 threads"
} >"$out/machine.txt"

# Reproduce the seven rotated methods from Round 6.
export FASTAKT_PREVIOUS_GPU=$root/previous FASTAKT_PREVIOUS=$root/previous/fastakt.hh
mkdir -p "$FASTAKT_PREVIOUS_GPU"
cp speedup/src/*.{hh,cu} "$FASTAKT_PREVIOUS_GPU/"
git show 593ebe4f:speedup/src/fastakt.hh >"$FASTAKT_PREVIOUS"
touch "$FASTAKT_PREVIOUS_GPU"/*.hh
echo "Building CPU and GPU engines"
bash speedup/build.sh >"$out/build.log" 2>&1
echo "Generating 1,000 events per particle count"
"$FASTAKT_BIN/make_events" "$FASTJET_DATA/Pythia-PtMin50-LHC-1000ev.dat" \
  "$FASTJET_DATA/pythia8-lhc14-minbias-allbatches.dat.gz" "$FASTAKT_EVENTS/n" 1000
(cd "$FASTAKT_EVENTS" && sha256sum n*.bin) >"$out/events.sha256"
if ! cmp -s speedup/events.sha256 "$out/events.sha256"; then
  echo "WARNING: inputs differ from the GTX 960 run. Cross-machine results are approximate." | tee "$out/input-warning.txt"
fi
echo "Running CTest, plugin regressions and stress tests"
ctest --test-dir "$FASTJET_BUILD" --output-on-failure >"$out/ctest.txt"
bash speedup/plugin/run_tests.sh >"$out/plugin.txt" 2>&1
grep '^PASS' "$out/plugin.txt"
[[ $(grep -c '^PASS' "$out/plugin.txt") == 5 ]] || die "Incomplete plugin tests"
for i in {0..5}; do
  "$FASTAKT_BIN/verify_stress" "$i" "$((31000+i))" 10 >>"$out/stress.txt"
done
echo "Timing 14 cases. Every method is validated against FastJet before timing."
export OMP_PROC_BIND=true OMP_PLACES=threads
"$FASTAKT_BIN/bench_compare" 7 "$FASTAKT_EVENTS"/n{50,100,200,500,1000,2000,5000}.bin \
  2> >(tee "$out/device.txt" >&2) | tee "$out/compare.txt"
python3 speedup/benchmark_summary.py "$out" | tee "$out/summary.txt"
tar -czf "$out.tar.gz" -C "$root/results" "$(basename "$out")"
echo "Results saved in $out"
echo "Shareable archive: $out.tar.gz"
