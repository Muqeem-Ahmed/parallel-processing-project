#!/usr/bin/env bash
# One command for the whole project:
#
#   ./run.sh            build -> correctness check -> scaling sweep -> results.csv -> plots
#   ./run.sh build      only build ./serial (gcc) and ./parallel (mpicc)
#   ./run.sh check      build + correctness tests (every run must print RESULT: MATCH)
#   ./run.sh demo       build + a short live demo of the built-in check
#   ./run.sh sweep      build + strong/weak scaling sweep + results.csv + plots
#   ./run.sh cluster    build + runs across the machines in cluster/hostfile
#   ./run.sh plots      only redraw plots/*.svg from results.csv
#
# Settings (environment variables, defaults in brackets):
#   PROCS [1 2 4 8]      process counts for the check and the sweep
#   REPS [3]             repetitions per point; the median is reported
#   STRONG_N [3000000]   vertices for strong scaling (fixed size)
#   WEAK_N0 [500000]     vertices per process for weak scaling (size = WEAK_N0 * p)
#   AVG_DEG [8]          average out-degree of the generated graphs
#   ITERS [50]           PageRank iterations per run (--tol 0: exactly ITERS)
#   SEED [42]            generator seed
#   CC [gcc] MPICC [mpicc] MPIRUN [mpirun] MPIRUN_ARGS []   tools and extra mpirun flags
#   HOSTFILE [cluster/hostfile]  CLUSTER_PROCS [2 4 8]       cluster mode only
#   IO_GRAPH []          optional edge-list file: also time MPI-IO reading it (logged only)
#
# What is timed (see src/parallel.c): the parallel time is MPI_Wtime after an
# MPI_Barrier, around graph construction + all PageRank iterations, i.e.
# computation + communication, the slowest rank's value. Input (file read or
# graph generation) and output writing are timed separately and only logged.
# The serial time covers the same work in src/serial.c.
set -euo pipefail
cd "$(dirname "$0")"

MODE=${1:-all}
PROCS=${PROCS:-"1 2 4 8"}
REPS=${REPS:-3}
STRONG_N=${STRONG_N:-3000000}
WEAK_N0=${WEAK_N0:-500000}
AVG_DEG=${AVG_DEG:-8}
ITERS=${ITERS:-50}
SEED=${SEED:-42}
CC=${CC:-gcc}
MPICC=${MPICC:-mpicc}
MPIRUN=${MPIRUN:-mpirun}
MPIRUN_ARGS=${MPIRUN_ARGS:-}
HOSTFILE=${HOSTFILE:-cluster/hostfile}
CLUSTER_PROCS=${CLUSTER_PROCS:-"2 4 8"}
IO_GRAPH=${IO_GRAPH:-}

CSV=results.csv
HEADER="size,procs,machines,time_serial,time_parallel,speedup,efficiency"
STAMP=$(date +%Y%m%d_%H%M%S)
mkdir -p logs plots
LOG=logs/run_${STAMP}.log
OVERSUB_NOTE=logs/oversubscribed.txt

say() { echo "$*" | tee -a "$LOG"; }
die() { echo "run.sh: $*" >&2; exit 1; }

# ---------------------------------------------------------------- build
build() {
    command -v "$CC" >/dev/null || die "$CC not found"
    command -v "$MPICC" >/dev/null || die "$MPICC not found (install Open MPI or MPICH)"
    say "== build"
    say "\$ $CC -O3 -std=c11 -Wall -Wextra -o serial src/serial.c -lm"
    "$CC" -O3 -std=c11 -Wall -Wextra -o serial src/serial.c -lm
    say "\$ $MPICC -O3 -std=c11 -Wall -Wextra -o parallel src/parallel.c -lm"
    "$MPICC" -O3 -std=c11 -Wall -Wextra -o parallel src/parallel.c -lm
}

# ---------------------------------------------------------------- mpirun helpers
CORES=$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 1)
IS_OPENMPI=0
if "$MPIRUN" --version 2>&1 | grep -qi "open mpi\|open-mpi\|openrte"; then IS_OPENMPI=1; fi

# mpi_cmd NP : prints the mpirun prefix for NP local processes. Adds
# --oversubscribe (Open MPI) when NP exceeds the cores, and records that,
# because running more processes than cores distorts speedup.
mpi_cmd() {
    local np=$1 extra=""
    if [ "$np" -gt "$CORES" ]; then
        [ "$IS_OPENMPI" = 1 ] && extra="--oversubscribe"
        echo "p=$np on $CORES cores (oversubscribed) $(date)" >>"$OVERSUB_NOTE"
    fi
    echo "$MPIRUN $MPIRUN_ARGS $extra -np $np"
}

# field LINE KEY : value of KEY=... in a TIMING/LOAD line.
field() { echo "$1" | tr ' ' '\n' | sed -n "s/^$2=//p"; }

# median V... : median of the arguments.
median() {
    printf '%s\n' "$@" | sort -g | awk '{ a[NR] = $1 }
        END { if (NR % 2) printf "%.6f\n", a[(NR + 1) / 2];
              else printf "%.6f\n", (a[NR / 2] + a[NR / 2 + 1]) / 2 }'
}

GEN_ARGS() { echo "--generate $1 --avg-degree $AVG_DEG --seed $SEED --tol 0 --max-iter $ITERS --top 0"; }

# serial_time N : sets TS to the median serial compute time for size N.
# (Sets a variable instead of printing, so the cache survives: $(...) would
# run it in a subshell.)
declare -A SERIAL_CACHE
serial_time() {
    local n=$1 times=() out line r
    if [ -n "${SERIAL_CACHE[$n]:-}" ]; then TS=${SERIAL_CACHE[$n]}; return; fi
    for r in $(seq "$REPS"); do
        out=$(./serial $(GEN_ARGS "$n") --output logs/serial_ranks.tmp) || die "serial run failed (n=$n)"
        line=$(echo "$out" | grep '^TIMING serial')
        echo "serial n=$n rep=$r $line" >>"$LOG"
        echo "$n,$r,$(field "$line" compute),$(field "$line" io_read),$(field "$line" io_write),$(field "$line" iters)" \
            >>logs/serial_detail.csv
        times+=("$(field "$line" compute)")
    done
    rm -f logs/serial_ranks.tmp
    SERIAL_CACHE[$n]=$(median "${times[@]}")
    TS=${SERIAL_CACHE[$n]}
}

# parallel_point EXP N NP PREFIX [OUTPUT] : REPS parallel runs; prints "median_total machines".
parallel_point() {
    local exp=$1 n=$2 np=$3 prefix=$4 output=${5:-} times=() out line load r m=1 oarg=""
    [ -n "$output" ] && oarg="--output $output"
    for r in $(seq "$REPS"); do
        out=$($prefix ./parallel $(GEN_ARGS "$n") --no-check $oarg 2>&1) \
            || { echo "$out" >>"$LOG"; die "parallel run failed (n=$n np=$np)"; }
        line=$(echo "$out" | grep '^TIMING parallel')
        load=$(echo "$out" | grep '^LOAD')
        echo "$exp n=$n np=$np rep=$r $line" >>"$LOG"
        echo "$exp n=$n np=$np rep=$r $load" >>"$LOG"
        m=$(field "$line" machines)
        echo "$exp,$n,$np,$m,$r,$(field "$line" total),$(field "$line" build),$(field "$line" iterate),$(field "$line" io_read),$(field "$line" io_write),$(field "$load" compute_min),$(field "$load" compute_max),$(field "$load" compute_avg),$(field "$load" comm_min),$(field "$load" comm_max),$(field "$load" comm_avg),$(field "$load" edges_min),$(field "$load" edges_max)" \
            >>logs/parallel_detail.csv
        times+=("$(field "$line" total)")
    done
    [ -n "$output" ] && rm -f "$output"
    echo "$(median "${times[@]}") $m"
}

# csv_row N NP M TS TP : one results.csv row with speedup and efficiency.
csv_row() {
    awk -v n="$1" -v p="$2" -v m="$3" -v ts="$4" -v tp="$5" 'BEGIN {
        s = ts / tp; printf "%d,%d,%d,%.6f,%.6f,%.4f,%.4f\n", n, p, m, ts, tp, s, s / p }'
}

init_detail_logs() {
    [ -f logs/serial_detail.csv ] || echo "size,rep,compute,io_read,io_write,iters" >logs/serial_detail.csv
    [ -f logs/parallel_detail.csv ] || echo "experiment,size,procs,machines,rep,total,build,iterate,io_read,io_write,compute_min,compute_max,compute_avg,comm_min,comm_max,comm_avg,edges_min,edges_max" \
        >logs/parallel_detail.csv
}

# ---------------------------------------------------------------- check / demo
check() {
    local maxp=1 p out
    for p in $PROCS; do [ "$p" -gt "$maxp" ] && maxp=$p; done
    say "== correctness check (process counts: $PROCS)"
    if ! MPIRUN="$(mpi_cmd "$maxp" | sed 's/ -np [0-9]*$//')" NPS="$PROCS" BIN=./parallel \
        bash tests/run_tests.sh 2>&1 | tee -a "$LOG"; then
        die "correctness check failed (see $LOG)"
    fi
    for p in $PROCS; do
        say "-- generated graph, 200000 vertices, $p process(es):"
        out=$($(mpi_cmd "$p") ./parallel --generate 200000 --avg-degree "$AVG_DEG" --top 0 2>&1) || true
        echo "$out" >>"$LOG"
        echo "$out" | grep -E "RESULT|Max \|parallel" || true
        echo "$out" | grep -q "^RESULT: MATCH" || die "no RESULT: MATCH for the generated graph on $p process(es)"
    done
}

demo() {
    say "== demo: lecture-29 bus-stop graph on 4 processes"
    $(mpi_cmd 4) ./parallel --input tests/bus_stops.txt --tol 1e-12 --max-iter 1000 --top 5 2>&1 | tee -a "$LOG"
    say "== demo: generated 1,000,000-vertex graph on 4 processes"
    $(mpi_cmd 4) ./parallel --generate 1000000 --avg-degree "$AVG_DEG" --top 5 2>&1 | tee -a "$LOG"
}

# ---------------------------------------------------------------- sweep
sweep() {
    init_detail_logs
    : >"$OVERSUB_NOTE"
    local tmp_csv rows p ts res tp m n
    tmp_csv=$(mktemp)
    echo "$HEADER" >"$tmp_csv"
    # Keep earlier multi-machine rows: they cannot be re-measured without the cluster.
    if [ -f "$CSV" ]; then
        awk -F, 'NR > 1 && $3 >= 2' "$CSV" >>"$tmp_csv" || true
    fi
    say "== strong scaling: N=$STRONG_N, p in {$PROCS}, $REPS reps, $ITERS iterations"
    serial_time "$STRONG_N"; ts=$TS
    say "   serial median: $ts s"
    for p in $PROCS; do
        res=$(parallel_point strong "$STRONG_N" "$p" "$(mpi_cmd "$p")" logs/parallel_ranks.tmp)
        tp=${res% *}; m=${res#* }
        csv_row "$STRONG_N" "$p" "$m" "$ts" "$tp" | tee -a "$tmp_csv" "$LOG"
    done
    say "== weak scaling: N=$WEAK_N0 x p, p in {$PROCS}"
    for p in $PROCS; do
        n=$((WEAK_N0 * p))
        serial_time "$n"; ts=$TS
        res=$(parallel_point weak "$n" "$p" "$(mpi_cmd "$p")" logs/parallel_ranks.tmp)
        tp=${res% *}; m=${res#* }
        csv_row "$n" "$p" "$m" "$ts" "$tp" | tee -a "$tmp_csv" "$LOG"
    done
    if [ -n "$IO_GRAPH" ]; then
        say "== MPI-IO read of $IO_GRAPH (logged in logs/parallel_detail.csv as 'io')"
        for p in $PROCS; do
            for r in $(seq "$REPS"); do
                line=$($(mpi_cmd "$p") ./parallel --input "$IO_GRAPH" --tol 0 --max-iter 1 --top 0 \
                       --no-check --output logs/io_ranks.tmp 2>&1 | grep '^TIMING parallel')
                echo "io,$IO_GRAPH,$p,$(field "$line" machines),$r,$(field "$line" total),,,$(field "$line" io_read),$(field "$line" io_write),,,,,,,," \
                    >>logs/parallel_detail.csv
            done
        done
        rm -f logs/io_ranks.tmp
    fi
    mv "$tmp_csv" "$CSV"
    say "== wrote $CSV"
    [ -s "$OVERSUB_NOTE" ] && say "NOTE: some runs were oversubscribed (see $OVERSUB_NOTE); state this in the report."
    true
}

# ---------------------------------------------------------------- cluster
cluster() {
    [ -f "$HOSTFILE" ] || die "no $HOSTFILE"
    grep -v '^\s*#' "$HOSTFILE" | grep -q 'REPLACE_ME' && die "edit $HOSTFILE first (replace the REPLACE_ME host names)"
    init_detail_logs
    [ -f "$CSV" ] || echo "$HEADER" >"$CSV"
    local clog=cluster/cluster_run_${STAMP}.log p ts res tp m
    local prefix="$MPIRUN $MPIRUN_ARGS -hostfile $HOSTFILE"
    {
        echo "# Cluster run, $(date)"
        echo "# Launched from: $(hostname)"
        echo "# Hostfile ($HOSTFILE):"; sed 's/^/#   /' "$HOSTFILE"
        echo "# MPI: $("$MPIRUN" --version 2>&1 | head -1)"
    } | tee "$clog"
    for p in $CLUSTER_PROCS; do
        echo "\$ $prefix -np $p ./parallel --input tests/bus_stops.txt --tol 1e-12 --max-iter 1000 --top 5" | tee -a "$clog"
        $prefix -np "$p" ./parallel --input tests/bus_stops.txt --tol 1e-12 --max-iter 1000 --top 5 2>&1 | tee -a "$clog"
        echo "\$ $prefix -np $p ./parallel --generate 200000 --avg-degree $AVG_DEG --top 5" | tee -a "$clog"
        $prefix -np "$p" ./parallel --generate 200000 --avg-degree "$AVG_DEG" --top 5 2>&1 | tee -a "$clog"
    done
    echo "# Timed strong-scaling runs (N=$STRONG_N, $REPS reps, median)" | tee -a "$clog"
    serial_time "$STRONG_N"; ts=$TS
    echo "serial (on $(hostname)) median: $ts s" | tee -a "$clog"
    for p in $CLUSTER_PROCS; do
        res=$(parallel_point cluster "$STRONG_N" "$p" "$prefix -np $p")
        tp=${res% *}; m=${res#* }
        csv_row "$STRONG_N" "$p" "$m" "$ts" "$tp" | tee -a "$clog"
        if [ "$m" -ge 2 ]; then
            csv_row "$STRONG_N" "$p" "$m" "$ts" "$tp" >>"$CSV"
        else
            echo "  (only 1 machine used: row not added to $CSV)" | tee -a "$clog"
        fi
    done
    grep -E "^cluster " "$LOG" >>"$clog" || true
    cp "$clog" cluster/cluster_run.log
    say "== cluster log saved to $clog (and cluster/cluster_run.log)"
}

# ---------------------------------------------------------------- plots
plots() {
    local note=""
    [ -s "$OVERSUB_NOTE" ] && note="Some points were run with --oversubscribe (more processes than cores)."
    if command -v python3 >/dev/null; then PY=python3; elif command -v python >/dev/null; then PY=python
    else say "python3 not found: plots not regenerated"; return 0; fi
    say "== plots"
    "$PY" plots/plot.py --csv "$CSV" --out plots --strong-n "$STRONG_N" --weak-n0 "$WEAK_N0" \
        --note "$note" | tee -a "$LOG"
}

case "$MODE" in
    all)     build; check; sweep; plots ;;
    build)   build ;;
    check)   build; check ;;
    demo)    build; demo ;;
    sweep)   build; sweep; plots ;;
    cluster) build; cluster; plots ;;
    plots)   plots ;;
    *)       sed -n '2,10p' "$0"; exit 2 ;;
esac
say "== done (log: $LOG)"
