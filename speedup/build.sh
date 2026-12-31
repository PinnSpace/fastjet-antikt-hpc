#!/bin/bash
# Builds everything in speedup/ against an unmodified FastJet. Usage, from anywhere:
#   bash speedup/build.sh
# FastJet itself must have been built first:
#   cmake -S . -B build/baseline -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-march=native -DFASTJET_ENABLE_ALLCXXPLUGINS=ON
#   cmake --build build/baseline -j4
# Override with FASTJET_BUILD=dir. The CPU must have AVX2, FMA and BMI.
set -e
cd "$(dirname "$0")/.."
B=$(realpath "${FASTJET_BUILD:-build/baseline}")
O=${FASTAKT_BIN:-$PWD/build/speedup/bin}
SRC=${FASTJET_SOURCE:-$PWD}
S=speedup/src
mkdir -p "$O"
F="-std=c++17 -O3 -march=native -DNDEBUG -I$B/include -I$SRC/include"
L="-L$B/src -lfastjet -Wl,-rpath,$B/src"
V='-DENGINE="fastakt5.hh" -DENGINE_CLASS=fakt5::Clusterer'
pids=()
run() { "$@" & pids+=($!); }
finish() { for p in "${pids[@]}"; do wait "$p"; done; pids=(); }

# the FastJet plugin
g++ $F -fPIC -shared -fopenmp -o $O/libfastakt.so speedup/plugin/AntiKtPlugin.cc $L -pthread
P="-L$O -lfastakt -Wl,-rpath,$O $L -pthread"
run g++ $F -fPIC -shared -o $O/libfastakt_shim.so speedup/plugin/test/shim_antikt.cc $P -ldl
run g++ $F -o $O/test_plugin speedup/plugin/test/test_plugin.cc $P
run g++ $F -o $O/bench_plugin speedup/plugin/test/bench_plugin.cc $P
finish
# engines on their own
run g++ $F -o $O/make_events $S/make_events.cc $L
run g++ $F -o $O/make_ghosts $S/make_ghosts.cc $L
run g++ $F -o $O/verify_ghosts $S/verify_ghosts.cc $L
run g++ $F $V -o $O/bench_latency $S/bench.cc $L
run g++ $F $V -o $O/verify_single $S/verify.cc $L
finish
run g++ $F -DBATCH=2 -o $O/verify_batch2 $S/verify_batch.cc $L
run g++ $F -DBATCH=3 -DGROUP=11 -o $O/verify_batch3 $S/verify_batch.cc $L
run g++ $F -DBATCH=3 -DGROUP=1 -o $O/verify_batch3_single $S/verify_batch.cc $L
finish
run g++ $F -o $O/verify_stress $S/verify_stress.cc
run g++ $F -pthread -o $O/batch_error $S/batch_error.cc
run g++ $F -fopenmp -o $O/bench_batch $S/bench_batch.cc $L
finish
run g++ $F -DBATCH=1 -DFAKT_FP32 -o $O/verify_batch_fp32 $S/verify_batch.cc $L
run g++ $F -o $O/bench_batch_st $S/bench_batch_st.cc
run g++ $F -DFAKT_FP32 -o $O/bench_batch_st_fp32 $S/bench_batch_st.cc
finish
compare=()
if [ -n "$FASTAKT_PREVIOUS" ]; then
  compare+=("-DPREVIOUS=\"$(realpath "$FASTAKT_PREVIOUS")\"")
fi
run g++ $F -fopenmp -o $O/intra $S/intra.cc
# GPU: needs NVRTC and the CUDA headers, which do not require nvcc or root:
#   uv pip install --target build/speedup/cuda nvidia-cuda-nvrtc-cu12==12.8.93 nvidia-cuda-runtime-cu12==12.8.90
C=$PWD/build/speedup/cuda/nvidia
if [ -d "$C/cuda_nvrtc" ]; then
  G="-I$C/cuda_runtime/include -I$C/cuda_nvrtc/include"
  GL="$C/cuda_nvrtc/lib/libnvrtc.so.12 -Wl,-rpath,$C/cuda_nvrtc/lib -l:libcuda.so.1"
  if [ -n "$FASTAKT_PREVIOUS_GPU" ]; then
    compare+=("-DPREVIOUS_GPU=\"$(realpath "$FASTAKT_PREVIOUS_GPU")\"")
  fi
  run g++ $F $G -fopenmp -DWITH_GPU "${compare[@]}" -o $O/bench_compare $S/bench_compare.cc $L $GL
  run g++ $F $G -fopenmp -o $O/bench_gpu $S/bench_gpu.cc $GL
  run g++ $F $G -o $O/verify_gpu $S/verify_gpu.cc $L $GL
else
  run g++ $F -fopenmp "${compare[@]}" -o $O/bench_compare $S/bench_compare.cc $L
  echo "GPU part skipped (no NVRTC in build/speedup/cuda)"
fi
finish
ls "$O"
