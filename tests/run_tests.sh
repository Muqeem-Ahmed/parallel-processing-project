#!/usr/bin/env bash
# Regression tests for pagerank_mpi. Run from the repository root:
#   tests/run_tests.sh                      # uses ./pagerank_mpi and mpirun
#   MPIRUN="mpiexec" tests/run_tests.sh     # MPICH or MS-MPI launcher
# Every case runs with 1, 2 and 4 processes (NPS overrides the list).
set -u
BIN=${BIN:-./pagerank_mpi}
MPIRUN=${MPIRUN:-mpirun --oversubscribe}
NPS=${NPS:-"1 2 4"}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
pass=0
fail=0

ok()  { pass=$((pass + 1)); echo "  PASS  $1"; }
bad() { fail=$((fail + 1)); echo "  FAIL  $1"; [ -f "$TMP/log" ] && sed 's/^/        | /' "$TMP/log"; }

# run NP ARGS... : runs the program, output in $TMP/log, returns its exit code.
run() { local np=$1; shift; $MPIRUN -np "$np" "$BIN" "$@" >"$TMP/log" 2>&1; }

# same_values A B TOL : files of "<id> <value>" lines hold the same ids and values within TOL.
same_values() {
    awk -v tol="$3" 'NR == FNR { a[$1] = $2; n++; next }
        { m++; if (!($1 in a)) { bad = 1; exit }
          d = $2 - a[$1]; if (d < 0) d = -d; if (d > tol) { bad = 1; exit } }
        END { exit (bad || n != m) }' "$1" "$2"
}

# expect NAME FILE TOL ID=VALUE... : output FILE matches the listed exact values.
expect() {
    local name=$1 file=$2 tol=$3; shift 3
    : >"$TMP/expected"
    for kv in "$@"; do echo "${kv%%=*} ${kv#*=}" >>"$TMP/expected"; done
    if same_values "$TMP/expected" "$file" "$tol"; then ok "$name"; else bad "$name"; fi
}

for np in $NPS; do
    echo "=== $np process(es) ==="

    # Lecture 29 bus stops (d = 0.85). Exact values from solving the linear system with fractions.
    if run "$np" --input tests/bus_stops.txt --verify --tol 1e-13 --max-iter 1000 \
           --output "$TMP/bus.$np"; then
        expect "bus stops: ranks match exact solution" "$TMP/bus.$np" 1e-10 \
            0=0.215829748844103 1=0.121727643258744 2=0.290399560675730 \
            3=0.218623233934239 4=0.153419813287185
        grep -q " 1. vertex      2 " "$TMP/log" && ok "bus stops: S3 (vertex 2) ranks first" \
            || bad "bus stops: S3 (vertex 2) ranks first"
    else
        bad "bus stops: run with --verify"
    fi

    # Lecture 26, Fig 5.6 spider trap with beta = 0.8: 15/148, 19/148, 95/148, 19/148.
    if run "$np" --input tests/spider_trap.txt --damping 0.8 --tol 1e-13 --max-iter 1000 --verify \
           --output "$TMP/trap.$np"; then
        expect "spider trap: slide values" "$TMP/trap.$np" 1e-10 \
            0=0.101351351351351 1=0.128378378378378 2=0.641891891891892 3=0.128378378378378
    else
        bad "spider trap: run with --verify"
    fi

    # Lecture 26, Fig 5.4 remove-solve-restore without taxation: 2/9, 4/9, 13/54, 3/9, 13/54.
    if run "$np" --input tests/dead_ends.txt --dead-ends remove --damping 1 --tol 1e-13 \
           --max-iter 1000 --verify --output "$TMP/rsr.$np"; then
        expect "dead ends (remove): slide values" "$TMP/rsr.$np" 1e-10 \
            0=0.222222222222222 1=0.444444444444444 2=0.240740740740741 \
            3=0.333333333333333 4=0.240740740740741
    else
        bad "dead ends (remove): run with --verify"
    fi

    # Same graph, redistribution: must sum to 1.
    if run "$np" --input tests/dead_ends.txt --verify; then
        grep -q "Sum of ranks    : 1.00000000" "$TMP/log" && ok "dead ends (redistribute): sums to 1" \
            || bad "dead ends (redistribute): sums to 1"
    else
        bad "dead ends (redistribute): run with --verify"
    fi

    # Comments, blank lines, duplicates, self-loop, isolated vertex, malformed lines.
    if run "$np" --input tests/edge_cases.txt --verify; then
        grep -q "Vertices        : 7" "$TMP/log" && grep -q "Edges           : 6 (1 duplicates" "$TMP/log" \
            && grep -q "Self-loops      : 1" "$TMP/log" && grep -q "skipped 6 malformed" "$TMP/log" \
            && grep -q "isolated: 1" "$TMP/log" && ok "edge cases: counts and PASS" \
            || bad "edge cases: counts and PASS"
    else
        bad "edge cases: run with --verify"
    fi
    if run "$np" --input tests/edge_cases.txt --strict; then
        bad "edge cases: --strict rejects malformed line"
    else
        grep -q "malformed input at line 12" "$TMP/log" && ok "edge cases: --strict stops at line 12" \
            || bad "edge cases: --strict stops at line 12"
    fi

    # Windows line endings plus a UTF-8 byte-order mark must parse identically.
    printf '\xEF\xBB\xBF' >"$TMP/crlf.txt"
    sed 's/$/\r/' tests/bus_stops.txt >>"$TMP/crlf.txt"
    if run "$np" --input "$TMP/crlf.txt" --tol 1e-13 --max-iter 1000 --output "$TMP/crlf.$np" \
        && grep -q "Malformed lines : 0" "$TMP/log" && same_values "$TMP/bus.$np" "$TMP/crlf.$np" 1e-15; then
        ok "CRLF + BOM input matches LF input"
    else
        bad "CRLF + BOM input matches LF input"
    fi

    # Empty graph: an error without --vertices, uniform ranks with it.
    printf '# nothing here\n' >"$TMP/empty.txt"
    if run "$np" --input "$TMP/empty.txt"; then bad "empty graph: rejected"
    else grep -q "graph is empty" "$TMP/log" && ok "empty graph: rejected" || bad "empty graph: rejected"; fi
    if run "$np" --input "$TMP/empty.txt" --vertices 4 --output "$TMP/iso.$np" --verify; then
        expect "4 isolated vertices: 1/4 each" "$TMP/iso.$np" 1e-15 0=0.25 1=0.25 2=0.25 3=0.25
    else
        bad "4 isolated vertices: run with --verify"
    fi

    # A graph with no cycle has nothing left after peeling.
    printf '0 1\n1 2\n' >"$TMP/path.txt"
    if run "$np" --input "$TMP/path.txt" --dead-ends remove; then bad "acyclic graph in remove mode: rejected"
    else grep -q "no core is left" "$TMP/log" && ok "acyclic graph in remove mode: rejected" \
        || bad "acyclic graph in remove mode: rejected"; fi

    # Synthetic graph, both dead-end modes.
    run "$np" --generate 3000 --avg-degree 6 --verify --top 3 --output "$TMP/gen.$np" \
        && ok "generated graph (redistribute) PASS" || bad "generated graph (redistribute) PASS"
    run "$np" --generate 3000 --avg-degree 6 --verify --top 3 --dead-ends remove \
        && ok "generated graph (remove) PASS" || bad "generated graph (remove) PASS"

    # The result must not depend on the number of processes.
    if [ "$np" != "1" ] && [ -f "$TMP/gen.1" ]; then
        same_values "$TMP/gen.1" "$TMP/gen.$np" 1e-14 && ok "generated graph: same ranks as 1 process" \
            || bad "generated graph: same ranks as 1 process"
    fi
done

echo "=== more processes than vertices ==="
if run 8 --input sample_graph.txt --verify; then ok "8 processes, 6 vertices"; else bad "8 processes, 6 vertices"; fi

echo "=== invalid arguments ==="
for args in "--generate 0" "--generate 10 --damping 0" "--generate 10 --damping 1.5" "--generate 10 --tol -1" \
            "--generate 10 --seed -1" "--generate 10 --dead-ends drop" "--generate 10 --max-iter" \
            "--input a --generate 5" "--generate 10 --vertices 3" "--bogus" ""; do
    # shellcheck disable=SC2086
    if run 1 $args; then bad "rejects: '$args'"; else ok "rejects: '$args'"; fi
done
if run 1 --input does_not_exist.txt; then bad "missing input file"
else grep -q "Failed to open input file" "$TMP/log" && ok "missing input file" || bad "missing input file"; fi

echo
echo "$pass passed, $fail failed"
[ "$fail" -eq 0 ]
