#!/usr/bin/env bash
# Correctness and edge-case tests for ./parallel (called by run.sh; also runnable alone):
#   tests/run_tests.sh                    # uses ./parallel and $MPIRUN
#   NPS="1 2 4 8" tests/run_tests.sh      # process counts to test
# Every parallel run also performs the built-in check against the serial
# computation and must print RESULT: MATCH; the generated-graph results are
# also compared with the separate ./serial program (SERIAL=path to change it).
set -u
BIN=${BIN:-./parallel}
SERIAL=${SERIAL:-./serial}
MPIRUN=${MPIRUN:-mpirun}
NPS=${NPS:-"1 2 4"}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
pass=0
fail=0

ok()  { pass=$((pass + 1)); echo "  PASS  $1"; }
bad() { fail=$((fail + 1)); echo "  FAIL  $1"; [ -f "$TMP/log" ] && sed 's/^/        | /' "$TMP/log" | tail -20; }

# run NP ARGS... : runs ./parallel, output in $TMP/log, returns its exit code.
run() { local np=$1; shift; $MPIRUN -np "$np" "$BIN" "$@" >"$TMP/log" 2>&1; }
matched() { grep -q "^RESULT: MATCH" "$TMP/log"; }

# same_values A B TOL : files of "<id> <value>" lines hold the same ids and values within TOL.
same_values() {
    awk -v tol="$3" 'NR == FNR { a[$1] = $2; n++; next }
        { m++; if (!($1 in a)) { bad = 1; exit }
          d = $2 - a[$1]; if (d < 0) d = -d; if (d > tol) { bad = 1; exit } }
        END { exit (bad || n != m) }' "$1" "$2"
}

# expect NAME FILE TOL ID=VALUE... : FILE holds exactly these values (within TOL).
expect() {
    local name=$1 file=$2 tol=$3; shift 3
    : >"$TMP/expected"
    for kv in "$@"; do echo "${kv%%=*} ${kv#*=}" >>"$TMP/expected"; done
    if same_values "$TMP/expected" "$file" "$tol"; then ok "$name"; else bad "$name"; fi
}

for np in $NPS; do
    echo "=== $np process(es) ==="

    # Lecture 29 bus stops (d = 0.85); exact values from solving the linear system in fractions.
    if run "$np" --input tests/bus_stops.txt --tol 1e-13 --max-iter 1000 --output "$TMP/bus.$np" \
        && matched; then
        expect "bus stops: MATCH and exact values" "$TMP/bus.$np" 1e-10 \
            0=0.215829748844103 1=0.121727643258744 2=0.290399560675730 \
            3=0.218623233934239 4=0.153419813287185
        grep -q " 1. vertex      2 " "$TMP/log" && ok "bus stops: S3 (vertex 2) ranks first" \
            || bad "bus stops: S3 (vertex 2) ranks first"
    else
        bad "bus stops: MATCH"
    fi

    # Lecture 26, Fig 5.6 spider trap, beta = 0.8: 15/148, 19/148, 95/148, 19/148.
    if run "$np" --input tests/spider_trap.txt --damping 0.8 --tol 1e-13 --max-iter 1000 \
           --output "$TMP/trap.$np" && matched; then
        expect "spider trap: MATCH and slide values" "$TMP/trap.$np" 1e-10 \
            0=0.101351351351351 1=0.128378378378378 2=0.641891891891892 3=0.128378378378378
    else
        bad "spider trap: MATCH"
    fi

    # Lecture 26, Fig 5.4, remove-solve-restore without taxation: 2/9, 4/9, 13/54, 3/9, 13/54.
    if run "$np" --input tests/dead_ends.txt --dead-ends remove --damping 1 --tol 1e-13 \
           --max-iter 1000 --output "$TMP/rsr.$np" && matched; then
        expect "dead ends (remove): MATCH and slide values" "$TMP/rsr.$np" 1e-10 \
            0=0.222222222222222 1=0.444444444444444 2=0.240740740740741 \
            3=0.333333333333333 4=0.240740740740741
    else
        bad "dead ends (remove): MATCH"
    fi

    # Same graph with redistribution: MATCH and the ranks sum to 1.
    if run "$np" --input tests/dead_ends.txt && matched && grep -q "Sum of ranks    : 1.00000000" "$TMP/log"; then
        ok "dead ends (redistribute): MATCH, sums to 1"
    else
        bad "dead ends (redistribute): MATCH, sums to 1"
    fi

    # Comments, blank lines, duplicates, self-loop, isolated vertex, malformed lines.
    if run "$np" --input tests/edge_cases.txt && matched \
        && grep -q "Vertices        : 7" "$TMP/log" && grep -q "Edges           : 6 (1 duplicates" "$TMP/log" \
        && grep -q "Self-loops      : 1" "$TMP/log" && grep -q "skipped 6 malformed" "$TMP/log" \
        && grep -q "isolated: 1" "$TMP/log"; then
        ok "edge cases: MATCH and counts"
    else
        bad "edge cases: MATCH and counts"
    fi
    if run "$np" --input tests/edge_cases.txt --strict; then
        bad "edge cases: --strict stops at line 12"
    else
        grep -q "malformed input at line 12" "$TMP/log" && ok "edge cases: --strict stops at line 12" \
            || bad "edge cases: --strict stops at line 12"
    fi

    # Windows line endings plus a UTF-8 byte-order mark parse identically.
    printf '\xEF\xBB\xBF' >"$TMP/crlf.txt"
    sed 's/$/\r/' tests/bus_stops.txt >>"$TMP/crlf.txt"
    if run "$np" --input "$TMP/crlf.txt" --tol 1e-13 --max-iter 1000 --output "$TMP/crlf.$np" && matched \
        && grep -q "Malformed lines : 0" "$TMP/log" && same_values "$TMP/bus.$np" "$TMP/crlf.$np" 1e-15; then
        ok "CRLF + BOM input: MATCH, same as LF"
    else
        bad "CRLF + BOM input: MATCH, same as LF"
    fi

    # Empty graph: an error without --vertices, uniform ranks with it.
    printf '# nothing here\n' >"$TMP/empty.txt"
    if run "$np" --input "$TMP/empty.txt"; then bad "empty graph: rejected"
    else grep -q "graph is empty" "$TMP/log" && ok "empty graph: rejected" || bad "empty graph: rejected"; fi
    if run "$np" --input "$TMP/empty.txt" --vertices 4 --output "$TMP/iso.$np" && matched; then
        expect "4 isolated vertices: MATCH, 1/4 each" "$TMP/iso.$np" 1e-15 0=0.25 1=0.25 2=0.25 3=0.25
    else
        bad "4 isolated vertices: MATCH"
    fi

    # A graph with no cycle leaves nothing after peeling.
    printf '0 1\n1 2\n' >"$TMP/path.txt"
    if run "$np" --input "$TMP/path.txt" --dead-ends remove; then bad "acyclic graph in remove mode: rejected"
    else grep -q "no core is left" "$TMP/log" && ok "acyclic graph in remove mode: rejected" \
        || bad "acyclic graph in remove mode: rejected"; fi

    # Synthetic graph, both dead-end modes.
    run "$np" --generate 20000 --avg-degree 6 --top 3 --output "$TMP/gen.$np" && matched \
        && ok "generated graph (redistribute): MATCH" || bad "generated graph (redistribute): MATCH"
    run "$np" --generate 20000 --avg-degree 6 --top 3 --dead-ends remove && matched \
        && ok "generated graph (remove): MATCH" || bad "generated graph (remove): MATCH"
    # The separate serial program (src/serial.c) must give the same ranks too.
    if [ -f "$TMP/gen.$np" ] && "$SERIAL" --generate 20000 --avg-degree 6 --top 0 --output "$TMP/serial_gen" >/dev/null 2>&1 \
        && same_values "$TMP/serial_gen" "$TMP/gen.$np" 1e-6; then
        ok "generated graph: same ranks as ./serial (within 1e-6)"
    else
        bad "generated graph: same ranks as ./serial (within 1e-6)"
    fi
    if [ "$np" != "1" ] && [ -f "$TMP/gen.1" ]; then
        same_values "$TMP/gen.1" "$TMP/gen.$np" 1e-14 && ok "generated graph: same ranks as 1 process" \
            || bad "generated graph: same ranks as 1 process"
    fi
done

echo "=== more processes than vertices ==="
if run 8 --input sample_graph.txt && matched; then ok "8 processes, 6 vertices: MATCH"; else bad "8 processes, 6 vertices: MATCH"; fi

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
