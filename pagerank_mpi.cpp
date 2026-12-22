#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

struct Config {
    std::string input_path;
    std::string output_path;
    int generate_n = 0;
    int avg_degree = 8;
    uint64_t seed = 42;
    double damping = 0.85;
    double tol = 1e-8;
    int max_iter = 100;
    int top_k = 10;
    bool verify = false;
    bool show_help = false;
};

struct CSRGraph {
    int num_vertices = 0;
    int num_edges = 0;
    int num_dangling = 0;
    std::vector<int> out_degree;
    std::vector<int> row_ptr; // incoming edges CSR: size num_vertices + 1
    std::vector<int> col_idx; // incoming source vertices: size num_edges
};

void print_usage(const char* prog) {
    std::cout
        << "Usage: " << prog << " [options]\n\n"
        << "Options:\n"
        << "  --input <path>      Load directed edge list (src dst per line)\n"
        << "  --generate <N>      Generate a synthetic directed graph with N vertices\n"
        << "  --avg-degree <K>    Average out-degree for --generate (default: 8)\n"
        << "  --seed <S>          RNG seed for --generate (default: 42)\n"
        << "  --damping <d>       Damping factor in (0, 1) (default: 0.85)\n"
        << "  --tol <eps>         L1 convergence threshold (default: 1e-8)\n"
        << "  --max-iter <M>      Maximum number of iterations (default: 100)\n"
        << "  --top <K>           Number of top-ranked vertices to display (default: 10)\n"
        << "  --output <path>     Write '<vertex_id> <rank>' to file sorted by vertex ID\n"
        << "  --verify            Compare MPI result against sequential PageRank on rank 0\n"
        << "  --help              Show this help message\n";
}

bool parse_int(const std::string& s, int& out) {
    try {
        size_t pos = 0;
        long long val = std::stoll(s, &pos);
        if (pos != s.size() || val < std::numeric_limits<int>::min() ||
            val > std::numeric_limits<int>::max()) {
            return false;
        }
        out = static_cast<int>(val);
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_uint64(const std::string& s, uint64_t& out) {
    try {
        size_t pos = 0;
        unsigned long long val = std::stoull(s, &pos);
        if (pos != s.size()) {
            return false;
        }
        out = static_cast<uint64_t>(val);
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_double(const std::string& s, double& out) {
    try {
        size_t pos = 0;
        double val = std::stod(s, &pos);
        if (pos != s.size() || !std::isfinite(val)) {
            return false;
        }
        out = val;
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_args(int argc, char** argv, Config& cfg, std::string& err) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_value = [&](const std::string& flag) -> const char* {
            if (i + 1 >= argc) {
                err = "Missing value for " + flag;
                return nullptr;
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            cfg.show_help = true;
            return true;
        } else if (arg == "--input") {
            const char* v = need_value(arg);
            if (!v) return false;
            cfg.input_path = v;
        } else if (arg == "--output") {
            const char* v = need_value(arg);
            if (!v) return false;
            cfg.output_path = v;
        } else if (arg == "--generate") {
            const char* v = need_value(arg);
            if (!v || !parse_int(v, cfg.generate_n) || cfg.generate_n <= 0) {
                err = "Invalid value for --generate (expected positive integer)";
                return false;
            }
        } else if (arg == "--avg-degree") {
            const char* v = need_value(arg);
            if (!v || !parse_int(v, cfg.avg_degree) || cfg.avg_degree < 0) {
                err = "Invalid value for --avg-degree (expected non-negative integer)";
                return false;
            }
        } else if (arg == "--seed") {
            const char* v = need_value(arg);
            if (!v || !parse_uint64(v, cfg.seed)) {
                err = "Invalid value for --seed (expected unsigned integer)";
                return false;
            }
        } else if (arg == "--damping") {
            const char* v = need_value(arg);
            if (!v || !parse_double(v, cfg.damping) || cfg.damping <= 0.0 ||
                cfg.damping >= 1.0) {
                err = "Invalid value for --damping (expected 0 < d < 1)";
                return false;
            }
        } else if (arg == "--tol") {
            const char* v = need_value(arg);
            if (!v || !parse_double(v, cfg.tol) || cfg.tol <= 0.0) {
                err = "Invalid value for --tol (expected positive number)";
                return false;
            }
        } else if (arg == "--max-iter") {
            const char* v = need_value(arg);
            if (!v || !parse_int(v, cfg.max_iter) || cfg.max_iter <= 0) {
                err = "Invalid value for --max-iter (expected positive integer)";
                return false;
            }
        } else if (arg == "--top") {
            const char* v = need_value(arg);
            if (!v || !parse_int(v, cfg.top_k) || cfg.top_k < 0) {
                err = "Invalid value for --top (expected non-negative integer)";
                return false;
            }
        } else if (arg == "--verify") {
            cfg.verify = true;
        } else {
            err = "Unknown argument: " + arg;
            return false;
        }
    }

    if (cfg.input_path.empty() && cfg.generate_n == 0) {
        err = "Specify either --input <path> or --generate <N>";
        return false;
    }
    if (!cfg.input_path.empty() && cfg.generate_n > 0) {
        err = "Cannot use both --input and --generate together";
        return false;
    }
    return true;
}

CSRGraph build_incoming_csr(int num_vertices, std::vector<std::pair<int, int>>& edges) {
    // Deduplicate (src, dst) pairs.
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());

    if (edges.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("Number of edges exceeds MPI int count limit");
    }

    CSRGraph g;
    g.num_vertices = num_vertices;
    g.num_edges = static_cast<int>(edges.size());
    g.out_degree.assign(num_vertices, 0);

    std::vector<int> in_degree(num_vertices, 0);
    for (const auto& [src, dst] : edges) {
        ++g.out_degree[src];
        ++in_degree[dst];
    }

    g.num_dangling = 0;
    for (int v = 0; v < num_vertices; ++v) {
        if (g.out_degree[v] == 0) {
            ++g.num_dangling;
        }
    }

    g.row_ptr.assign(num_vertices + 1, 0);
    for (int v = 0; v < num_vertices; ++v) {
        g.row_ptr[v + 1] = g.row_ptr[v] + in_degree[v];
    }

    g.col_idx.assign(g.num_edges, 0);
    std::vector<int> cursor(g.row_ptr.begin(), g.row_ptr.end() - 1);
    for (const auto& [src, dst] : edges) {
        g.col_idx[cursor[dst]++] = src;
    }

    return g;
}

CSRGraph load_edge_list(const std::string& path) {
    std::ifstream in(path);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open input file: " + path);
    }

    std::vector<std::pair<int, int>> edges;
    int max_id = -1;
    std::string line;
    size_t line_no = 0;

    while (std::getline(in, line)) {
        ++line_no;
        auto first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos || line[first] == '#') {
            continue;
        }
        std::istringstream iss(line);
        long long src = -1;
        long long dst = -1;
        if (!(iss >> src >> dst) || src < 0 || dst < 0 ||
            src >= std::numeric_limits<int>::max() ||
            dst >= std::numeric_limits<int>::max()) {
            throw std::runtime_error("Invalid edge at line " + std::to_string(line_no));
        }
        edges.emplace_back(static_cast<int>(src), static_cast<int>(dst));
        max_id = std::max(max_id, static_cast<int>(std::max(src, dst)));
    }

    if (max_id < 0) {
        throw std::runtime_error("Input file contains no valid edges: " + path);
    }

    return build_incoming_csr(max_id + 1, edges);
}

CSRGraph generate_graph(int n, int avg_degree, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> node_dist(0, n - 1);

    std::vector<std::pair<int, int>> edges;
    edges.reserve(static_cast<size_t>(n) * static_cast<size_t>(std::max(1, avg_degree)));

    // Mark ~2% of vertices as dangling nodes to exercise dangling-mass handling.
    int dangling_stride = (n >= 50) ? 50 : 0;

    for (int src = 0; src < n; ++src) {
        if (dangling_stride > 0 && (src % dangling_stride) == dangling_stride - 1) {
            continue;
        }
        for (int k = 0; k < avg_degree; ++k) {
            int dst = node_dist(rng);
            if (dst == src && n > 1) {
                dst = (dst + 1) % n;
            }
            edges.emplace_back(src, dst);
        }
    }

    return build_incoming_csr(n, edges);
}

std::vector<double> sequential_pagerank(const CSRGraph& g, double damping,
                                        double tol, int max_iter,
                                        int& out_iters, double& out_diff) {
    const int n = g.num_vertices;
    std::vector<double> rank_vec(n, 1.0 / static_cast<double>(n));
    std::vector<double> next_vec(n, 0.0);

    out_iters = 0;
    out_diff = 0.0;

    for (int iter = 0; iter < max_iter; ++iter) {
        double dangling_sum = 0.0;
        for (int v = 0; v < n; ++v) {
            if (g.out_degree[v] == 0) {
                dangling_sum += rank_vec[v];
            }
        }

        const double base = (1.0 - damping) / static_cast<double>(n) +
                            damping * (dangling_sum / static_cast<double>(n));

        double diff = 0.0;
        for (int dst = 0; dst < n; ++dst) {
            double sum = 0.0;
            for (int e = g.row_ptr[dst]; e < g.row_ptr[dst + 1]; ++e) {
                int src = g.col_idx[e];
                sum += rank_vec[src] / static_cast<double>(g.out_degree[src]);
            }
            next_vec[dst] = base + damping * sum;
            diff += std::fabs(next_vec[dst] - rank_vec[dst]);
        }

        rank_vec.swap(next_vec);
        out_iters = iter + 1;
        out_diff = diff;

        if (diff < tol) {
            break;
        }
    }

    return rank_vec;
}

} // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    Config cfg;
    std::string parse_err;
    if (!parse_args(argc, argv, cfg, parse_err)) {
        if (rank == 0) {
            std::cerr << "Error: " << parse_err << "\n\n";
            print_usage(argv[0]);
        }
        MPI_Finalize();
        return 1;
    }

    if (cfg.show_help) {
        if (rank == 0) {
            print_usage(argv[0]);
        }
        MPI_Finalize();
        return 0;
    }

    CSRGraph global_graph;
    int n = 0;
    int init_ok = 1;

    if (rank == 0) {
        try {
            if (!cfg.input_path.empty()) {
                global_graph = load_edge_list(cfg.input_path);
            } else {
                global_graph = generate_graph(cfg.generate_n, cfg.avg_degree, cfg.seed);
            }
            n = global_graph.num_vertices;
        } catch (const std::exception& ex) {
            std::cerr << "Error: " << ex.what() << "\n";
            init_ok = 0;
        }
    }

    MPI_Bcast(&init_ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (!init_ok) {
        MPI_Finalize();
        return 1;
    }

    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (n <= 0) {
        if (rank == 0) {
            std::cerr << "Error: Graph must contain at least one vertex.\n";
        }
        MPI_Finalize();
        return 1;
    }

    // 1D contiguous row-wise (destination-vertex) partitioning across ranks.
    std::vector<int> counts(size, 0);
    std::vector<int> displs(size, 0);
    const int base_count = n / size;
    const int rem = n % size;
    for (int p = 0; p < size; ++p) {
        counts[p] = base_count + (p < rem ? 1 : 0);
        if (p > 0) {
            displs[p] = displs[p - 1] + counts[p - 1];
        }
    }

    const int local_n = counts[rank];
    const int my_start = displs[rank];

    // Broadcast out-degrees to all ranks.
    std::vector<int> out_degree(n, 0);
    if (rank == 0) {
        out_degree = global_graph.out_degree;
    }
    MPI_Bcast(out_degree.data(), n, MPI_INT, 0, MPI_COMM_WORLD);

    // Prepare incoming-edge CSR scatter metadata on rank 0.
    std::vector<int> global_in_degree;
    std::vector<int> edge_counts(size, 0);
    std::vector<int> edge_displs(size, 0);

    if (rank == 0) {
        global_in_degree.resize(n);
        for (int v = 0; v < n; ++v) {
            global_in_degree[v] = global_graph.row_ptr[v + 1] - global_graph.row_ptr[v];
        }
        for (int p = 0; p < size; ++p) {
            const int start_v = displs[p];
            const int end_v = start_v + counts[p];
            edge_displs[p] = global_graph.row_ptr[start_v];
            edge_counts[p] = global_graph.row_ptr[end_v] - global_graph.row_ptr[start_v];
        }
    }

    // Scatter per-vertex incoming degrees and build local row_ptr via prefix sum.
    int dummy_int = 0;
    std::vector<int> local_in_degree(local_n, 0);
    MPI_Scatterv(
        (rank == 0 && !global_in_degree.empty()) ? global_in_degree.data() : &dummy_int,
        counts.data(),
        displs.data(),
        MPI_INT,
        local_n > 0 ? local_in_degree.data() : &dummy_int,
        local_n,
        MPI_INT,
        0,
        MPI_COMM_WORLD);

    std::vector<int> local_row_ptr(local_n + 1, 0);
    for (int i = 0; i < local_n; ++i) {
        local_row_ptr[i + 1] = local_row_ptr[i] + local_in_degree[i];
    }
    const int local_nnz = local_row_ptr[local_n];

    // Scatter incoming source vertex indices.
    std::vector<int> local_col_idx(local_nnz, 0);
    MPI_Scatterv(
        (rank == 0 && !global_graph.col_idx.empty()) ? global_graph.col_idx.data() : &dummy_int,
        edge_counts.data(),
        edge_displs.data(),
        MPI_INT,
        local_nnz > 0 ? local_col_idx.data() : &dummy_int,
        local_nnz,
        MPI_INT,
        0,
        MPI_COMM_WORLD);

    // Initialize PageRank vector and local buffer.
    std::vector<double> rank_vec(n, 1.0 / static_cast<double>(n));
    std::vector<double> local_new_rank(local_n, 0.0);
    double dummy_double = 0.0;

    int iters = 0;
    double global_diff = 0.0;

    MPI_Barrier(MPI_COMM_WORLD);
    const double t_start = MPI_Wtime();

    for (int iter = 0; iter < cfg.max_iter; ++iter) {
        double local_dangling = 0.0;
        for (int i = 0; i < local_n; ++i) {
            const int v = my_start + i;
            if (out_degree[v] == 0) {
                local_dangling += rank_vec[v];
            }
        }

        double global_dangling = 0.0;
        MPI_Allreduce(&local_dangling, &global_dangling, 1, MPI_DOUBLE, MPI_SUM,
                      MPI_COMM_WORLD);

        const double base = (1.0 - cfg.damping) / static_cast<double>(n) +
                            cfg.damping * (global_dangling / static_cast<double>(n));

        double local_diff = 0.0;
        for (int i = 0; i < local_n; ++i) {
            double sum = 0.0;
            const int row_begin = local_row_ptr[i];
            const int row_end = local_row_ptr[i + 1];
            for (int e = row_begin; e < row_end; ++e) {
                const int src = local_col_idx[e];
                sum += rank_vec[src] / static_cast<double>(out_degree[src]);
            }
            const double val = base + cfg.damping * sum;
            local_new_rank[i] = val;
            local_diff += std::fabs(val - rank_vec[my_start + i]);
        }

        MPI_Allreduce(&local_diff, &global_diff, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        MPI_Allgatherv(
            local_n > 0 ? local_new_rank.data() : &dummy_double,
            local_n,
            MPI_DOUBLE,
            rank_vec.data(),
            counts.data(),
            displs.data(),
            MPI_DOUBLE,
            MPI_COMM_WORLD);

        iters = iter + 1;
        if (global_diff < cfg.tol) {
            break;
        }
    }

    const double elapsed = MPI_Wtime() - t_start;

    int exit_code = 0;
    if (rank == 0) {
        const double rank_sum = std::accumulate(rank_vec.begin(), rank_vec.end(), 0.0);

        std::cout << std::fixed;
        std::cout << "PageRank (MPI)\n";
        std::cout << "  Vertices      : " << global_graph.num_vertices << "\n";
        std::cout << "  Edges         : " << global_graph.num_edges << "\n";
        std::cout << "  Dangling nodes: " << global_graph.num_dangling << "\n";
        std::cout << "  MPI ranks     : " << size << "\n";
        std::cout << "  Damping       : " << std::setprecision(4) << cfg.damping << "\n";
        std::cout << "  Iterations    : " << iters << " / " << cfg.max_iter << "\n";
        std::cout << "  Final L1 diff : " << std::scientific << std::setprecision(6)
                  << global_diff << "\n";
        std::cout << "  Sum of ranks  : " << std::fixed << std::setprecision(8)
                  << rank_sum << "\n";
        std::cout << "  Elapsed time  : " << std::fixed << std::setprecision(6)
                  << elapsed << " s\n";

        if (cfg.top_k > 0) {
            const int show = std::min(cfg.top_k, n);
            std::vector<int> order(n);
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(
                order.begin(), order.begin() + show, order.end(),
                [&](int a, int b) {
                    if (rank_vec[a] != rank_vec[b]) {
                        return rank_vec[a] > rank_vec[b];
                    }
                    return a < b;
                });

            std::cout << "\nTop " << show << " vertices:\n";
            for (int i = 0; i < show; ++i) {
                const int v = order[i];
                std::cout << "  " << std::setw(2) << (i + 1) << ". vertex "
                          << std::setw(6) << v << " : " << std::fixed
                          << std::setprecision(8) << rank_vec[v] << "\n";
            }
        }

        if (!cfg.output_path.empty()) {
            std::ofstream out(cfg.output_path);
            if (!out.is_open()) {
                std::cerr << "Error: Failed to write output file: "
                          << cfg.output_path << "\n";
                exit_code = 1;
            } else {
                out << std::fixed << std::setprecision(10);
                for (int v = 0; v < n; ++v) {
                    out << v << " " << rank_vec[v] << "\n";
                }
                std::cout << "\nWrote ranks to " << cfg.output_path << "\n";
            }
        }

        if (cfg.verify) {
            int seq_iters = 0;
            double seq_diff = 0.0;
            const std::vector<double> seq_rank = sequential_pagerank(
                global_graph, cfg.damping, cfg.tol, cfg.max_iter, seq_iters, seq_diff);

            double max_abs_err = 0.0;
            for (int v = 0; v < n; ++v) {
                max_abs_err = std::max(max_abs_err, std::fabs(rank_vec[v] - seq_rank[v]));
            }

            constexpr double kVerifyTol = 1e-11;
            const bool pass = max_abs_err < kVerifyTol;
            std::cout << "\nVerification vs sequential:\n";
            std::cout << "  Sequential iters: " << seq_iters << "\n";
            std::cout << "  Max abs error   : " << std::scientific << std::setprecision(6)
                      << max_abs_err << "\n";
            std::cout << "  Status          : " << (pass ? "PASS" : "FAIL") << "\n";
            if (!pass) {
                exit_code = 1;
            }
        }
    }

    MPI_Bcast(&exit_code, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return exit_code;
}
