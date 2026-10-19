#!/bin/bash
# Collect median time and GFLOPS from the run-*.sh logs ($RASSM_HOME/logs/K256)
# into one CSV per scheme in $RASSM_HOME/output.

# check if RASSM_HOME is set
if [ -z "$RASSM_HOME" ]; then
    echo "RASSM_HOME is not set. Please set it to the path of the RASSM repository"
    exit 1
fi

# check that the run-*.sh logs exist
if [ ! -d "$RASSM_HOME/logs" ]; then
    echo "RASSM_HOME/logs does not exist. Please run the evaluation before using this script"
    exit 1
fi
indir="$RASSM_HOME/logs"
outdir="$RASSM_HOME/output"
mkdir -p "$outdir"

testdir="$indir/K256/rassm-*/thread_*/"
# shellcheck disable=SC2086,SC2116  # unquoted on purpose: expands the glob in $testdir
testdir=$(echo $testdir)

# check if the expanded test directory name exists
if [ ! -d "$testdir" ]; then
    echo "RASSM output directory $testdir does not exist. Please run the evaluation before using this script"
    exit 1
fi

# Thread count and K from the test directory name, .../K<K>/rassm-*/thread_<threads>/
# (the last path components, so RASSM_HOME can be at any depth)
threads=$(basename "$testdir" | cut -d'_' -f2)

kvalue=$(basename "$(dirname "$(dirname "$testdir")")" | cut -d'K' -f2)

# Matrix names: the per-matrix directories of the RASSM run.
files=$(ls "$testdir")

# print the extraction configuration
echo "Extraction configuration"
echo "Threads: $threads"
echo "Feature value: $kvalue"
echo "Output directory: $outdir"

for s in K${kvalue}; do
    algo=$(ls "$indir/$s")

    # shellcheck disable=SC2086  # ls output split into directory names on purpose
    for alg in $algo; do

        for t in $threads; do
            thread="thread_$t"

            echo -e "Processing: \t$alg -- threads: $thread"

            # report if both <alg>.cache and <alg>.l3.cache log directories exist
            if [[ -d $indir/$s/$alg.cache ]] && [[ -d $indir/$s/$alg.l3.cache ]]; then
                echo "Found cache and l3.cache for $alg"
            fi

            outname="${outdir}/${alg}_${t}core_${s}.csv"

            echo "mtx,runtime,gflops" > "$outname"

            # shellcheck disable=SC2086  # ls output split into matrix names on purpose
            for d in $files; do
                temp=$(ls "$indir/$s/$alg/$thread/$d"/*.out)
                runfile=${temp[0]}

                if [ "$(uname)" == "Darwin" ] && [[ $(stat -f '%z' "$runfile") -lt 10 ]]; then
                    echo -e "\t\t\tERROR, ${d} did not run for ${alg} ${t}core ${s}"
                    echo "${d},0,0" >> "$outname"
                    continue
                elif [ "$(uname)" == "Linux" ] && [[ $(stat -c%s "$runfile") -lt 10 ]]; then
                    echo -e "\t\t\tERROR, ${d} did not run for ${alg} ${t}core ${s}"
                    echo "${d},0,0" >> "$outname"
                    continue
                fi

                medtime=$(sed '2q;d' "${runfile}" | cut -d':' -f2 | tr -d '[:blank:] ')
                gflop=$( grep "GFLOPS" "${runfile}" | cut -d':' -f2 | tr -d '[:blank:]')

                echo "${d},${medtime},${gflop}" >> "$outname"
            done

        done

    done

done
