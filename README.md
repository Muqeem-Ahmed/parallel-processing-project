# Parallel PageRank with MPI (C++17)

A distributed-memory PageRank (lectures 26-29) in C++17 with MPI (OpenMPI, MPICH or MS-MPI).

```
v(t+1) = beta * M * v(t) + (1 - beta) * e / n        beta = 0.85 by default (--damping)
```

The iteration stops when the L1 change `sum |v(t+1) - v(t)|` drops below `--tol`, or after `--max-iter` iterations.

## Build and run

```bash
make                       # mpic++ -O3 -std=c++17
make test                  # tests/run_tests.sh with 1, 2 and 4 processes
mpirun -np 4 ./pagerank_mpi --input tests/bus_stops.txt --verify
mpirun -np 4 ./pagerank_mpi --generate 50000 --avg-degree 10 --verify
mpirun -np 4 ./pagerank_mpi --input tests/dead_ends.txt --dead-ends remove --damping 1
```

With MPICH or MS-MPI, use `make test MPIRUN=mpiexec`.

## Input format

One directed edge `src dst` per line. IDs are non-negative integers, 0-based, separated by spaces or tabs.

- **Skipped silently:** blank lines, `#` comment lines, trailing `# comments`, CRLF line endings, a UTF-8 byte-order mark.
- **Merged:** duplicate edges count as a single link.
- **Kept:** self-loops are real links, as in the spider trap of lecture 26.
- **Vertex count:** `n = largest ID + 1`. Unused IDs below the largest one are isolated vertices. `--vertices N` declares more of them, or a graph with no edges at all.
- **Malformed lines** (`1 abc`, `-1 2`, `2`, `1 2 3`, `4 2.5`, IDs above 2147483646) are skipped and reported with line numbers. With `--strict`, the first one aborts the run.

## Options

| Flag | Description | Default |
| --- | --- | --- |
| `--input <path>` | Load directed edge list | — |
| `--generate <N>` | Deterministic synthetic graph with `N` vertices (every 50th vertex is a dead end) | — |
| `--avg-degree <K>` | Out-degree per vertex for `--generate` | `8` |
| `--seed <S>` | RNG seed for `--generate` | `42` |
| `--vertices <N>` | Vertex count for `--input` (isolated vertices) | largest ID + 1 |
| `--damping <d>` | Damping factor beta in `(0, 1]`; `1` = no taxation, as in the slides' v = Mv examples | `0.85` |
| `--tol <eps>` | L1 convergence threshold | `1e-8` |
| `--max-iter <M>` | Maximum iterations | `100` |
| `--dead-ends <mode>` | `redistribute` or `remove` (remove, solve, restore) | `redistribute` |
| `--strict` | Abort on the first malformed line | off |
| `--top <K>` | Number of top-ranked vertices to print | `10` |
| `--output <path>` | Write `<vertex_id> <rank>` lines sorted by vertex ID | — |
| `--verify` | Compare against an independent sequential implementation on rank 0 | off |
| `--help` | Show usage | — |

## Dead ends: two methods, two different answers

**`redistribute` (default).** A surfer at a dead end jumps to a uniformly random page. Every iteration, the total rank D held by dead ends is added back as `beta * D / n` to every vertex. The matrix stays column-stochastic, so the ranks always sum to 1. Spider traps and disconnected parts are handled by the `(1 - beta)/n` teleport term (lecture 26, "one trick, three problems").

**`remove` (lecture 26, "remove, solve, restore").**
1. Repeatedly delete vertices with out-degree 0, together with their in-edges. New dead ends can appear after each round.
2. Run PageRank on the remaining core, teleporting only within the core.
3. Restore the deleted vertices in reverse order with `PR(x) = sum over p -> x of PR(p) / outdeg(p)`, using the out-degree in the original graph.

The two give different numbers because they model different surfers:

- **Who the dead ends' mass goes to.** Redistribution sends it to every page, dead ends included. Remove/restore never lets mass pass through a dead end: during the solve, a core page's links to deleted pages simply don't exist.
- **Whether the ranks sum to 1.** Restoration uses the original out-degree, so a core page such as A (out-degree 2 in the core, 3 originally) passes 1/3 of its score to C *in addition to* the full score it already distributed inside the core. The restored values come on top of a core that already sums to 1, so the total exceeds 1. The result is a score, not a probability distribution.
- **Teleport targets and β.** Teleport covers `n` vertices in one method and only the core in the other. Restored vertices get no teleport share and no factor β.
- **Isolated vertices.** Under remove/restore they get rank 0, because they have no predecessors.
- **Acyclic graphs.** On a graph with no cycle, peeling removes everything and remove/restore has nothing left to solve. The program reports this case as an error.

Lecture 26, Fig 5.4 (`tests/dead_ends.txt`; vertices A..E = 0..4; E is a dead end, and C becomes one once E is removed):

| method | A | B | C | D | E | sum |
| --- | --- | --- | --- | --- | --- | --- |
| remove, beta = 1 (slides) | 2/9 | 4/9 | 13/54 | 3/9 | 13/54 | 1.481 |
| remove, beta = 0.85 | 0.2339 | 0.4327 | 0.2446 | 0.3333 | 0.2446 | 1.489 |
| redistribute, beta = 1 | 0.15 | 0.20 | 0.20 | 0.20 | 0.25 | 1 |
| redistribute, beta = 0.85 | 0.1564 | 0.2007 | 0.2007 | 0.2007 | 0.2416 | 1 |

Redistribution ranks E, the dead end, highest: everything that reaches C flows on to E, and E then shares it with everyone. Remove/restore ranks B highest.

## Parallel design

Every phase runs on all ranks; rank 0 does no more than the others except printing.

| Phase | What happens | MPI calls and why |
| --- | --- | --- |
| Read | The file is cut into P equal byte ranges. A line belongs to the rank holding its first byte. Each rank also reads the byte before its range, to know whether it starts mid-line, and reads past its range end to finish its last line. | `MPI_File_open`, `MPI_File_read_at_all`: collective reads let MPI-IO merge requests. The few extra tail bytes use independent `MPI_File_read_at`, since only some ranks need them. `MPI_Exscan` counts newlines before each range, so error messages carry global line numbers. |
| Generate | Each rank generates the out-edges of its own block of source vertices. Every source vertex has its own RNG stream, so the graph is identical for any P. | none |
| Partition | Contiguous vertex ranges balanced by **weight = in-degree + 1** (in-edges plus the vertex's own update), not by vertex count. | `MPI_Reduce_scatter` sums the in-degree histograms and gives each rank only its block (half the traffic of an `Allreduce`). `MPI_Exscan` provides the global prefix weight. `MPI_Allreduce` combines each rank's count of vertices below every split target into the P boundaries. |
| Build | Edges are sorted by destination and sent to the owner of the destination. Every copy of an edge then sits on one rank, so local sort + unique makes deduplication global. | `MPI_Alltoall` exchanges counts, then `MPI_Alltoallv` the edges themselves (each target's edges form one contiguous run, so nothing is copied). `MPI_Reduce_scatter` turns local source counts into out-degrees for each owner. |
| Iterate | Each rank updates its own rows of the incoming CSR (sparse; no dense matrix). It exchanges `contrib[v] = rank[v] / outdeg[v]` rather than the rank, which removes all divisions from the edge loop and means no rank needs other ranks' out-degrees. | `MPI_Allgatherv` of contributions (row partitioning means a row can reference any source). One `MPI_Allreduce` of 2 doubles per iteration carries both the L1 change and the next iteration's dead-end mass, fused to halve the latency cost. |
| Remove/restore | Peeling rounds; restore rounds run from last to first. | Per peel round, `MPI_Allreduce` (anything removed?) and `MPI_Reduce_scatter` (out-degree decrements for predecessors on other ranks). Per restore round, one `MPI_Allgatherv`. |
| Output | Each rank formats its own lines. | `MPI_Exscan` of byte counts gives file offsets, then `MPI_File_set_size` and `MPI_File_write_at_all`. Top-k: each rank's local top-k goes to rank 0 with `MPI_Gather`, which needs only k·P values. |
| Errors | A failure on one rank (unreadable file, bad `--vertices`, `--strict`) stops every rank at the same point. | `MPI_Allreduce(MIN)` inside `require_all`. An exception raised on one rank only (such as out of memory) uses `MPI_Abort`. |

On a skewed test graph (50,000 vertices, in-degree concentrated on low IDs, 4 ranks), the busiest rank's edge count fell from 250,570 with vertex-count blocks to 111,071. The limit is that one vertex's row can't be split, so a single hub with more than E/P in-links still dominates its rank.

### Parts that are not parallel, and why

- **The iterations themselves.** v(t+1) needs all of v(t), so iterations run one after another; only the work inside each iteration is split.
- **Peeling and restoring rounds** (`remove` mode) form a dependency chain: round k+1's dead ends are only known once round k has been applied. A long chain of dead ends (a path of length L) needs L rounds.
- **The convergence decision** is one global number per iteration. Every rank waits for the reduction, which makes it a synchronisation point.
- **Printing** and the top-k merge happen on rank 0, but they only touch k·P values.
- **`--verify`** runs the sequential reference on rank 0 by design: it must be an independent serial computation.

### Where communication could be reduced further

- **Ghost exchange instead of `Allgatherv`.** Each rank needs only the contributions of sources that appear in its rows. A precomputed `MPI_Alltoallv` (or `MPI_Neighbor_alltoallv`) of just those entries replaces O(n) traffic per rank per iteration with O(cut edges). It pays off for graphs with locality.
- **2D (block) partitioning,** as in lecture 27's "organise M in blocks": a √P × √P grid cuts per-rank vector traffic to O(n/√P). It needs a row reduction plus a column broadcast per iteration.
- **Fewer convergence checks:** checking every k iterations removes k−1 of every k Allreduce latencies, at the cost of up to k−1 extra iterations. Overlapping the Allreduce with computation (`MPI_Iallreduce`) is another option.
- **Sparse histograms:** the in/out-degree `Reduce_scatter` calls send an n-length array from each rank. Run-length (vertex, count) pairs via `Alltoallv` would send only the vertices that rank actually touches.
- **Single precision for contributions** halves the bytes, at a cost in accuracy.

### Limits

- Vertex IDs must be below 2^31 − 1, because MPI counts are `int`.
- At most about 10^9 edges per rank, for the same reason.
- Each rank stores the full contribution vector (8n bytes), which is inherent to 1D row partitioning.

## Tests

`tests/run_tests.sh` runs every case with 1, 2 and 4 processes. It compares against exact fractions and checks that results do not depend on the process count.

- `tests/bus_stops.txt`: lecture 29 activity (S1..S5 = 0..4, d = 0.85). S3 ranks first (0.2904), so the transfer terminal goes at S3. Exact answer: S1 66986/310365 ≈ 0.2158, S2 7556/62073 ≈ 0.1217, S3 5137402/17690805 ≈ 0.2904, S4 67853/310365 ≈ 0.2186, S5 542824/3538161 ≈ 0.1534.
- `tests/spider_trap.txt`: Fig 5.6 with beta = 0.8, which gives the slide's 15/148, 19/148, 95/148, 19/148.
- `tests/dead_ends.txt`: Fig 5.4 with `--dead-ends remove --damping 1`, which gives the slide's 2/9, 4/9, 13/54, 3/9, 13/54.
- `tests/edge_cases.txt`: comments, duplicates, a self-loop, an isolated vertex and malformed lines.
- **Other cases:** empty graph, `--vertices`, CRLF + BOM, acyclic graph in remove mode, more processes than vertices, invalid arguments, a missing file, and generated graphs in both modes with `--verify`.

The `--verify` reference shares only the line parser with the MPI path. It reads the file serially, builds its own CSR, and runs a sequential PageRank (or a queue-based remove/solve/restore) for the same number of iterations, then requires a max abs difference below 1e-11.
