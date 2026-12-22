# Parallel PageRank with MPI (C++17)

A distributed-memory implementation of the PageRank algorithm using C++17 and MPI (OpenMPI/MPICH).

## Algorithm & Parallel Design

- **Graph Representation**: Incoming-edge Compressed Sparse Row (CSR) built on rank 0 after deduplicating directed edges `(src, dst)`.
- **Partitioning**: 1D contiguous row-wise (destination-vertex) partitioning across all MPI ranks.
  - Each rank receives its slice of incoming degrees (`MPI_Scatterv`), computes local CSR offsets via prefix sum, and receives its slice of incoming source vertex IDs (`MPI_Scatterv`).
  - `out_degree` is broadcast to all ranks (`MPI_Bcast`).
- **Power Iteration**:
  1. Each rank accumulates its local dangling-node rank mass (`out_degree[v] == 0`), summed globally with `MPI_Allreduce`.
  2. Each rank updates the PageRank value for its owned destination vertices and accumulates the local L1 residual.
  3. Global L1 residual is computed with `MPI_Allreduce`.
  4. Updated rank slices are exchanged with `MPI_Allgatherv`.
  5. Iteration stops when `global_diff < tol` or `max_iter` is reached.
- **Verification**: `--verify` runs a sequential reference on rank 0 and asserts `max_i |r_mpi[i] - r_seq[i]| < 1e-11`.

## Build

Requires an MPI C++ compiler (`mpic++`), e.g. OpenMPI (`openmpi-bin` and `libopenmpi-dev`).

```bash
make
```

## Usage

```bash
mpirun -np 4 ./pagerank_mpi --input sample_graph.txt --verify
mpirun -np 4 ./pagerank_mpi --generate 50000 --avg-degree 10 --verify
```

### CLI Options

| Flag | Description | Default |
| --- | --- | --- |
| `--input <path>` | Load directed edge list (`src dst` per line, `#` comments allowed) | — |
| `--generate <N>` | Generate a deterministic synthetic directed graph with `N` vertices (~2% dangling) | — |
| `--avg-degree <K>` | Average out-degree for `--generate` | `8` |
| `--seed <S>` | RNG seed for `--generate` | `42` |
| `--damping <d>` | Damping factor in `(0, 1)` | `0.85` |
| `--tol <eps>` | L1 convergence threshold | `1e-8` |
| `--max-iter <M>` | Maximum iterations | `100` |
| `--top <K>` | Number of top-ranked vertices to print | `10` |
| `--output <path>` | Write `<vertex_id> <rank>` sorted by vertex ID | — |
| `--verify` | Verify MPI result against sequential PageRank on rank 0 | off |
| `--help` | Show usage | — |

## Targets

- `make` — compile `pagerank_mpi`
- `make test` — run verification with 1, 4, and 8 ranks on `sample_graph.txt`
- `make bench` — run synthetic 50,000-vertex benchmark on 1, 2, and 4 ranks
- `make clean` — remove compiled binary
