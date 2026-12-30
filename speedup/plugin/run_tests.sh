#!/bin/bash
# Tests of the FastJet plugin, after speedup/build.sh:
#  1. test_plugin: plugin and cluster_events() against FastJet's anti-kt
#  2. FastJet's own ctest with every anti-kt clustering redirected to the plugin
#  3. FastJet's md5 regressions (regression-tests/test-all-algs.pl), likewise redirected;
#     only if the fastjet-validation data are in build/validation/data (or $FASTJET_DATA)
cd "$(dirname "$0")/../.." || exit 1
B=$(realpath "${FASTJET_BUILD:-build/baseline}")
O=${FASTAKT_BIN:-$PWD/build/speedup/bin}
DATA=${FASTJET_DATA:-build/validation/data}
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
status=0
# result NAME EXITCODE LOG [SHIMLOG]: a redirected test only counts if something was redirected
result() {
  local n=""
  if [ -n "$4" ]; then
    n=$(awk '{s+=$1} END{print s+0}' "$4" 2>/dev/null); n=${n:-0}
    if [ "$n" = 0 ]; then echo "FAIL  $1: nothing went through the plugin"; status=1; return; fi
    n=", $n clusterings through the plugin"
  fi
  if [ "$2" = 0 ]; then echo "PASS  $1$n"; else echo "FAIL  $1$n"; tail -20 "$3"; status=1; fi
}

"$O/test_plugin" "${FASTAKT_EVENTS:-build/speedup/ev}"/n{50,100,200,500,1000,2000,5000}.bin > "$T/plugin" 2>&1
result "test_plugin" $? "$T/plugin"
grep -E "identical history|cluster_events:" "$T/plugin" | sed 's/^/      /'

(cd "$B" && FASTAKT_SHIM_LOG=$T/n0 LD_PRELOAD=$O/libfastakt_shim.so "${CTEST:-ctest}" --output-on-failure > "$T/ctest" 2>&1); rc=$?
result "FastJet ctest ($(grep -o '[0-9]*% tests passed.*' "$T/ctest"))" $rc "$T/ctest" "$T/n0"

if [ -d "$DATA" ]; then
  i=0
  for options in "" "-strat 1 -areas" "-strat 1 -bkgds"; do
    i=$((i+1))
    (FASTAKT_SHIM_LOG=$T/n$i LD_PRELOAD=$O/libfastakt_shim.so perl "${FASTJET_SOURCE:-$PWD}/regression-tests/test-all-algs.pl" -datadir "$DATA" \
      -fjtp-exec "$B/example/fastjet_timing_plugins" -nev 100 $options > "$T/r$i" 2>&1) &
  done
  wait
  i=0
  for options in "all strategies" "areas" "backgrounds"; do
    i=$((i+1))
    grep -q "All available tests passed" "$T/r$i"; rc=$?
    result "FastJet md5 regressions, $options ($(grep -c ' OK' "$T/r$i") OK, $(grep antikt "$T/r$i" | grep -c ' OK') of them anti-kt)" $rc "$T/r$i" "$T/n$i"
  done
else
  echo "SKIP  md5 regressions: no $DATA"
fi
exit $status
