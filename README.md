# Parallel PageRank with MPI (C)

PageRank by power iteration (lectures 26-29), in C11:

```
v(t+1) = beta * M * v(t) + (1 - beta) * e / n        beta = 0.85 by default (--damping)
```

The iteration stops when the L1 change `sum |v(t+1) - v(t)|` falls below `--tol`, or after `--max-iter` iterations.

| Path | What it is |
|---|---|
| `src/serial.c` | Serial PageRank, the ground truth (gcc) |
| `src/parallel.c` | MPI PageRank (mpicc); self-contained, with the built-in check against a serial computation |
| `run.sh` | One command: build, correctness check, scaling sweep, `results.csv`, plots |
| `results.csv` | One row per measured run: `size,procs,machines,time_serial,time_parallel,speedup,efficiency` |
| `plots/` | `plot.py` (standard library only) and the three SVG plots it draws |
| `cluster/` | `hostfile` and the saved log of a multi-machine run |
| `tests/` | Small graphs from the lectures plus `run_tests.sh` |
| `logs/` | Per-run timing details (computation, communication, load balance, file I/O) |
| `report/` | `report.html`, the source of `report.pdf` |

## Build and run

```bash
./run.sh                 # everything: build, check, sweep, results.csv, plots
./run.sh check           # build + correctness tests (each run must print RESULT: MATCH)
./run.sh demo            # short live demo of the built-in check
./run.sh cluster         # runs across the machines in cluster/hostfile
PROCS="1 2 4" REPS=5 STRONG_N=2000000 ./run.sh sweep   # change the sweep
```

By hand:

```bash
gcc   -O3 -std=c11 -Wall -Wextra -o serial   src/serial.c   -lm
mpicc -O3 -std=c11 -Wall -Wextra -o parallel src/parallel.c -lm

./serial --input tests/bus_stops.txt
mpirun -np 4 ./parallel --input tests/bus_stops.txt          # ends with RESULT: MATCH
mpirun -np 4 ./parallel --generate 1000000 --avg-degree 8
mpirun -np 4 ./parallel --input tests/dead_ends.txt --dead-ends remove --damping 1
```

With MPICH, use `MPIRUN=mpiexec ./run.sh`. If you run more processes than cores, Open MPI needs `--oversubscribe`. run.sh adds it automatically and records it in `logs/oversubscribed.txt`, because oversubscribed runs distort speedup.

## Built-in correctness check

Unless `--no-check` is given, `parallel` collects its ranks on process 0 (`MPI_Gatherv`). Process 0 rebuilds the whole graph and computes PageRank again with a serial copy of the `serial.c` algorithm. It then compares the two vectors element by element and prints `Max |parallel - serial|` followed by `RESULT: MATCH` (every difference ≤ 1e-6) or `RESULT: MISMATCH`, with exit code 1 on a mismatch.

## How the parallel version works

1. Every process reads the same input (or generates the same random graph), so no communication is needed to agree on the graph.
2. The vertices are split into equal blocks, one per process. Each process builds the incoming-link lists of its own vertices. `MPI_Allreduce` adds up the out-degree counts.
3. In every iteration, each process computes the new ranks of its own vertices. `MPI_Allreduce` adds up the total change and the dead-end rank, and `MPI_Allgatherv` shares rank/out-degree of every vertex with all processes.
4. `MPI_Gatherv` collects the ranks on process 0, which prints and writes the results.

## Options (both programs)

```
--input <path>      directed edge list: 'src dst' per line, '#' comments
--generate <N>      synthetic directed graph with N vertices
--avg-degree <K>    out-degree per vertex for --generate (default 8)
--seed <S>          RNG seed for --generate (default 42); the graph does not depend on the process count
--vertices <N>      vertex count for --input (default: largest ID + 1)
--damping <d>       beta in (0, 1]; 1 = no taxation (default 0.85)
--tol <eps>         L1 stopping tolerance; 0 = always run --max-iter iterations (default 1e-8)
--max-iter <M>      maximum iterations (default 100)
--dead-ends <mode>  redistribute (default) or remove (remove, solve, restore)
--strict            stop at the first malformed line instead of skipping it
--top <K>           print the K best vertices (default 10; 0 = none)
--output <path>     write '<vertex_id> <rank>' lines sorted by ID (process 0 writes it)
--no-check          parallel only: skip the built-in comparison with serial
```

## Input format

One directed edge `src dst` per line, with 0-based non-negative integer IDs separated by spaces or tabs.

- Blank lines, `#` comments, trailing `# comments`, CRLF line endings and a UTF-8 byte-order mark are skipped.
- Duplicate edges are merged.
- Self-loops are kept (the spider trap in lecture 26 is one).
- `n` is the largest ID + 1. IDs with no edges are isolated vertices.
- Malformed lines (`1 abc`, `-1 2`, `2`, `1 2 3`, `4 2.5`, IDs above 2147483646) are skipped, and the first five are reported with their line numbers. Under `--strict`, the first one stops the run.
- An empty graph is rejected unless `--vertices N` is given, in which case every vertex gets rank 1/N.

## Dead ends

- `redistribute` (default): the rank held by dead ends is spread evenly over all vertices on every iteration (`beta * D / n`), so the ranks always sum to 1.
- `remove`: the lecture-27 method. Dead ends are removed recursively, PageRank is solved on the remaining core, and the removed vertices are then restored in reverse order. The restored ranks sum to more than 1. For Figure 5.4 with beta = 1 this gives A..E = 2/9, 4/9, 13/54, 3/9, 13/54.

## Tests

```bash
NPS="1 2 4" tests/run_tests.sh       # run.sh check does this with PROCS
```

The tests cover these cases:

- the exact lecture-29 bus-stop values, where S3 must rank first;
- the spider trap (Figure 5.6);
- Figure 5.4 in both dead-end modes;
- a file with comments, duplicate edges, a self-loop, malformed lines and an isolated vertex;
- `--strict`;
- CRLF input with a byte-order mark;
- an empty graph, and a graph with no core left after peeling;
- more processes than vertices;
- 11 invalid arguments.

Every parallel run must print `RESULT: MATCH`.
