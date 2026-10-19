#!/bin/bash
# Basic test: runs RASSM and every baseline on the small matrix in data/test
# and checks each kernel's output against the reference SpMM / SDDMM.
#
# usage: bash scripts/run_basic_test.sh [path to the rassm binary]
# The binary defaults to $RASSM_BUILD/rassm (or build/rassm). The ASpT
# baseline is tested too when the aspt binary sits next to it.
# Exits non-zero if any run fails.

RASSM_HOME="${RASSM_HOME:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
EXE="${1:-${RASSM_BUILD:-$RASSM_HOME/build}/rassm}"
ASPT="$(dirname "$EXE")/aspt"
MTX="$RASSM_HOME/data/test/FA.mtx"

if [ ! -x "$EXE" ]; then
    echo "rassm binary not found at $EXE. Build it first (see the README) or pass its path."
    exit 1
fi
if [ ! -f "$MTX" ]; then
    echo "test matrix not found at $MTX"
    exit 1
fi

# A small feature size and cache budget keep the test quick.
COMMON=(--m "$MTX" --feature 128 --threads 4 --numruns 5 --layers 2
        --targCache 524288 --cache-split 4 --oi-aware 1)

failures=0

check() {   # check <label> <output> <exit status> <pass string>
    local gflops
    gflops=$(echo "$2" | grep -m1 "GFLOPS:" | awk '{print $2}')
    if [ "$3" -ne 0 ] || ! echo "$2" | grep -q "$4"; then
        printf '  FAIL  %s (exit %d)\n' "$1" "$3"
        failures=$((failures + 1))
    else
        printf '  ok    %-40s %s GFLOPS\n' "$1" "${gflops:-n/a}"
    fi
}

for kernel in spmm sddmm; do
    # INTEL_MKL needs the Intel compiler build and is not run here.
    for scheme in RASSM CSR_32 CSF_US CSF_UO JSTREAM; do
        # the tile sizes run-csf-us.sh and run-csf-uo.sh use
        extra=()
        if [ "$scheme" = CSF_US ]; then extra=(--Ti 128 --Tj 128); fi
        if [ "$scheme" = CSF_UO ]; then extra=(--fixed-nnzs 128); fi
        out=$("$EXE" "${COMMON[@]}" "${extra[@]}" --type "$scheme" --kernel "$kernel" 2>/dev/null)
        check "$kernel $scheme" "$out" $? "Is correct? 1"
    done
done

# The temporal options go through their own paths in the tiler.
for flags in "--temporal-output 1" "--temporal-input 1" "--temporal-input 1 --temporal-output 1"; do
    # shellcheck disable=SC2086  # $flags is a list of options
    out=$("$EXE" "${COMMON[@]}" --type RASSM --kernel spmm $flags 2>/dev/null)
    check "spmm RASSM $flags" "$out" $? "Is correct? 1"
done

if [ -x "$ASPT" ]; then
    # aspt <matrix> <feature> <layers> <runs> <threads>
    out=$("$ASPT" "$MTX" 128 2 5 4 2>/dev/null)
    check "spmm ASPT" "$out" $? "ASpT Correct? 1"
else
    echo "  skip  ASPT (no aspt binary next to rassm)"
fi

echo
if [ $failures -ne 0 ]; then
    echo "$failures run(s) FAILED"
    exit 1
fi
echo "all runs passed"
