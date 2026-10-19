#!/bin/bash
# RASSM SpMM over every matrix in $RASSM_DATASET (also needs RASSM_HOME, RASSM_BUILD).
# usage: run-rassm.sh <K> <cache-split> <temporal-output> <temporal-input> <oi-aware>
# Ri and Rj are positional arguments 11 and 12 (default 64).
typename="rassm"

# check if environment variable RASSM_HOME is set
if [ -z "$RASSM_HOME" ]; then
    echo "RASSM_HOME is not set. Please set it to the path of the RASSM repository"
    exit 1
fi

# Logs go under $RASSM_HOME/logs/K<feature>/<scheme>.
output_dir="$RASSM_HOME/logs"
mkdir -p "$output_dir"

# check if environment variable RASSM_DATASET is set
if [ -z "$RASSM_DATASET" ]; then
    echo "RASSM_DATASET is not set. Please set it to the path of the dataset"
    exit 1
fi

# check if environment variable RASSM_BUILD is set
if [ -z "$RASSM_BUILD" ]; then
    echo "RASSM_BUILD is not set. Please set it to the path of the build directory"
    exit 1
fi

mpath=$RASSM_DATASET
epath=$RASSM_BUILD

feature=$1
split=$2
temporal_output=$3
temporal_input=$4
oi_aware=$5
Ri=${11:-64}
Rj=${12:-64}

executable="${epath}/rassm"

# One thread per physical core, across all sockets.
cores=$(lscpu | grep "Core(s) per socket" | awk '{print $4}')
sockets=$(lscpu | grep "Socket(s)" | awk '{print $2}')
cores=$(($cores * $sockets))
threads=$cores

# Per-core L2 size in bytes, from sysfs. The lscpu fallback is only right on
# util-linux < 2.37: newer lscpu reports the aggregate ("192 MiB (96 instances)").
l2_bytes=$(cat /sys/devices/system/cpu/cpu0/cache/index2/size 2>/dev/null | \
           awk '/K$/{gsub(/K/,"");print $1*1024;next} /M$/{gsub(/M/,"");print $1*1048576;next} {print $1}')
if [ -z "$l2_bytes" ] || [ "$l2_bytes" -le 0 ] 2>/dev/null; then
    l2_cache=$(lscpu | grep "L2 cache" | awk '{print $3}')
# keep the digits: older lscpu reports e.g. "2048K"
    l2_cache=$(echo "$l2_cache" | sed 's/[^0-9]*//g')
    l2_bytes=$((l2_cache * 1024))
fi
l2_cache=$((l2_bytes / 1024))
# L2 ways, assuming 64 KB per way
l2_ways=$(($l2_cache / 64))

# print the configuration
echo "Run configuration"
echo "Threads: $threads"
echo "Cores: $cores"
echo "L2 Cache: $l2_cache KB"
echo "L2 Ways: $l2_ways"
echo "Matrix path: $mpath"

greedy=1
nruns=50
kernel="spmm"
layers=4


let cachesize=$l2_cache*1024

opath="${output_dir}/K${feature}/${typename}-ti-${temporal_input}-to-${temporal_output}"

logfile="${opath}/thread_${threads}.log"
errfile="${opath}/thread_${threads}.err"
touch "${logfile}"
touch "${errfile}"

tfile="${opath}/run.out"
efile="${opath}/run.err"
for matrix in "$mpath"/*
do
    matrix_name=$(basename "${matrix}")
    ofilepath="${opath}/thread_${threads}/${matrix_name}"

    if [[ -d ${ofilepath} ]]; then
        continue
    fi

    mkdir -p "${ofilepath}"
    echo "${matrix_name}"
    ofile="${ofilepath}/$typename.out"
    out_e_file="${ofilepath}/$typename.err"

    if test -f "${ofile}"; then
        rm "${ofile}"
    fi
    matrix_path="${mpath}/${matrix_name}/${matrix_name}.mtx"
    OMP_NUM_THREADS=${threads} OMP_PROC_BIND=true OMP_PLACES="cores(${cores})" "${executable}" --m "${matrix_path}" --feature "${feature}" --threads ${threads} --numruns ${nruns} --Ri "${Ri}" --Rj "${Rj}" --targCache ${cachesize} --layers ${layers} --greedy ${greedy} --cache-split "${split}" --temporal-output "${temporal_output}" --temporal-input "${temporal_input}" --oi-aware "${oi_aware}"  --kernel ${kernel}  2>"$efile" >"$tfile"

    grep "Median Time" "$tfile" >> "${ofile}"
    grep "GFLOPS" "$tfile" >> "${ofile}"
    echo $'\n\n' >> "${ofile}"

    cat "$tfile" >> "$logfile"
    echo "$matrix" >> "${errfile}"
    cat "$efile" >> "${errfile}"
    cat "$efile" >> "${out_e_file}"
done

rm "$tfile"
rm "$efile"

