// Distributed PageRank with MPI (lectures 26-29).
//
//   v(t+1) = beta * M * v(t) + (1 - beta) * e / n
//
// Dead ends (pages with no out-links) are handled in one of two ways:
//   redistribute (default): a surfer at a dead end teleports to a random page,
//                 so the dead ends' rank mass is spread evenly over all n
//                 vertices every iteration and the ranks keep summing to 1.
//   remove:       the slides' "remove, solve, restore": peel dead ends away
//                 (repeatedly, new ones may appear), solve on the remaining
//                 core, then restore the peeled vertices in reverse order with
//                 PR(x) = sum over predecessors p of PR(p) / outdeg(p).
//
// Pipeline (every phase runs on all ranks):
//   1. read    MPI-IO: each rank parses one byte range of the edge list.
//   2. build   edge-balanced 1D partition by destination vertex, Alltoallv of
//              edges to their owner, deduplication, local incoming CSR,
//              out-degrees via Reduce_scatter.
//   3. iterate local sparse matrix-vector product over owned rows,
//              Allgatherv of the per-vertex contributions, one fused
//              Allreduce for the L1 change and the dangling mass.
//   4. output  MPI-IO collective write, distributed top-k, optional
//              verification against a sequential implementation.

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace
{

    // ============================================================== types

    enum class DeadEndMode
    {
        Redistribute,
        Remove
    };

    struct Config
    {
        std::string input_path;
        std::string output_path;
        int generate_n = 0;
        int avg_degree = 8;
        uint64_t seed = 42;
        double damping = 0.85;
        double tol = 1e-8;
        int max_iter = 100;
        int top_k = 10;
        int num_vertices = 0; // --vertices: declared vertex count for --input (0 = max ID + 1)
        DeadEndMode dead_ends = DeadEndMode::Redistribute;
        bool strict = false;
        bool verify = false;
        bool show_help = false;
    };

    struct Edge
    {
        int src;
        int dst;
    };
    // Edges travel through MPI as pairs of MPI_INT, which needs this layout.
    static_assert(sizeof(Edge) == 2 * sizeof(int), "Edge must be two packed ints");

    // The communicator and this process's place in it. Passed explicitly instead
    // of being kept in globals so that every function's MPI dependencies are visible.
    struct Ctx
    {
        MPI_Comm comm;
        int rank;
        int size;
    };

    // Thrown on every rank at the same point after a collective error check, so
    // all ranks unwind together and nobody is left waiting in a collective. The
    // message has already been printed by the time it is thrown.
    struct FatalError : std::runtime_error
    {
        FatalError() : std::runtime_error("fatal error (already reported)") {}
    };

    // Edges of one rank's share of the input, before redistribution.
    struct ParsedInput
    {
        std::vector<Edge> edges;
        long long max_id = -1;              // largest vertex ID seen by this rank
        long long malformed = 0;            // malformed lines seen by this rank
        std::vector<long long> bad_samples; // (line number, reason) pairs, first few only
    };

    // One rank's slice of the graph: the vertices it owns and their in-edges.
    struct LocalGraph
    {
        int n = 0;                   // global vertex count
        int first = 0;               // first owned vertex
        int local_n = 0;             // number of owned vertices
        std::vector<int> counts;     // owned-vertex count per rank (MPI recvcounts)
        std::vector<int> displs;     // first owned vertex per rank (MPI displacements)
        std::vector<int> row_ptr;    // incoming CSR offsets, size local_n + 1
        std::vector<int> col_idx;    // source vertex of each in-edge
        std::vector<int> out_degree; // out-degree of each owned vertex in the full graph
    };

    struct GraphStats
    {
        long long raw_edges = 0;    // edges read, duplicates included
        long long unique_edges = 0; // edges after deduplication
        long long self_loops = 0;
        long long dangling = 0;    // out-degree 0
        long long no_in_links = 0; // in-degree 0
        long long isolated = 0;    // in-degree 0 and out-degree 0
        long long min_local_edges = 0;
        long long max_local_edges = 0;
    };

    struct IterResult
    {
        int iters = 0;
        double diff = 0.0;
        bool converged = false;
    };

    // Sequential incoming-edge CSR; used only by --verify.
    struct CSRGraph
    {
        int num_vertices = 0;
        int num_edges = 0;
        std::vector<int> out_degree;
        std::vector<int> row_ptr; // incoming edges CSR: size num_vertices + 1
        std::vector<int> col_idx; // incoming source vertices: size num_edges
    };

    constexpr int kMaxBadSamples = 5;
    // The largest accepted vertex ID: n = max_id + 1 must still fit in an int,
    // because MPI counts and displacements are ints.
    constexpr long long kMaxVertexId = std::numeric_limits<int>::max() - 1;
    // Largest single MPI-IO transfer; keeps the int count argument in range.
    constexpr long long kIoPiece = 1LL << 30;
    enum BadReason : int
    {
        kNotTwoIds = 1,
        kIdTooLarge = 2
    };

    // ============================================================== MPI helpers

    // @brief Returns a pointer usable as an MPI buffer even for an empty vector.
    // @param v Vector whose storage is handed to MPI.
    // @return v.data(), or the address of a dummy object when v is empty.
    // std::vector::data() may be null when empty, and some MPI implementations
    // reject null buffers even with a zero count. The dummy is never accessed.
    template <class T>
    T *mpi_buf(std::vector<T> &v)
    {
        static T dummy{};
        return v.empty() ? &dummy : v.data();
    }

    // @brief Const overload of mpi_buf, for send buffers.
    // @param v Vector whose storage is handed to MPI.
    // @return v.data(), or the address of a dummy object when v is empty.
    template <class T>
    const T *mpi_buf(const std::vector<T> &v)
    {
        static const T dummy{};
        return v.empty() ? &dummy : v.data();
    }

    // @brief Collective error check. If `ok` is false on any rank, the lowest
    //        failing rank prints `msg` and every rank throws FatalError.
    // @param ctx Communicator context.
    // @param ok  This rank's local success flag.
    // @param msg Message describing the failure on this rank.
    // @return Nothing; returns normally only if every rank passed ok == true.
    // A failure seen by one rank must still stop all of them at the same point;
    // otherwise the other ranks would block forever in the next collective.
    void require_all(const Ctx &ctx, bool ok, const std::string &msg)
    {
        int mine = ok ? ctx.size : ctx.rank;
        int first_failed = ctx.size;
        MPI_Allreduce(&mine, &first_failed, 1, MPI_INT, MPI_MIN, ctx.comm);
        if (first_failed == ctx.size)
            return;
        if (ctx.rank == first_failed)
            std::cerr << "Error: " << msg << "\n";
        throw FatalError();
    }

    // @brief Fails on every rank for a condition all ranks already agree on
    //        (e.g. a globally reduced value); rank 0 prints the message.
    // @param ctx Communicator context.
    // @param msg Message to print.
    // @return Never returns; throws FatalError.
    [[noreturn]] void fail_all(const Ctx &ctx, const std::string &msg)
    {
        if (ctx.rank == 0)
            std::cerr << "Error: " << msg << "\n";
        throw FatalError();
    }

    // @brief Splits [0, n) into `parts` contiguous blocks whose sizes differ by at most one.
    // @param n      Number of items.
    // @param parts  Number of blocks.
    // @param counts [out] Block sizes.
    // @param displs [out] Block starting indices.
    // @return Nothing.
    void uniform_blocks(int n, int parts, std::vector<int> &counts, std::vector<int> &displs)
    {
        counts.assign(parts, 0);
        displs.assign(parts, 0);
        const int base = n / parts;
        const int rem = n % parts;
        for (int p = 0; p < parts; ++p)
        {
            counts[p] = base + (p < rem ? 1 : 0);
            if (p > 0)
                displs[p] = displs[p - 1] + counts[p - 1];
        }
    }

    // ============================================================== arguments

    // @brief Prints the command-line help.
    // @param prog Program name (argv[0]).
    // @return Nothing.
    void print_usage(const char *prog)
    {
        std::cout
            << "Usage: " << prog << " [options]\n\n"
            << "Options:\n"
            << "  --input <path>      Load directed edge list (src dst per line, '#' comments)\n"
            << "  --generate <N>      Generate a synthetic directed graph with N vertices\n"
            << "  --avg-degree <K>    Average out-degree for --generate (default: 8)\n"
            << "  --seed <S>          RNG seed for --generate (default: 42)\n"
            << "  --vertices <N>      Vertex count for --input; IDs without edges are isolated\n"
            << "                      vertices (default: largest ID + 1)\n"
            << "  --damping <d>       Damping factor beta in (0, 1]; 1 = no taxation (default: 0.85)\n"
            << "  --tol <eps>         L1 convergence threshold (default: 1e-8)\n"
            << "  --max-iter <M>      Maximum number of iterations (default: 100)\n"
            << "  --dead-ends <mode>  redistribute (default) or remove (remove, solve, restore)\n"
            << "  --strict            Abort on the first malformed input line instead of skipping it\n"
            << "  --top <K>           Number of top-ranked vertices to display (default: 10)\n"
            << "  --output <path>     Write '<vertex_id> <rank>' to file sorted by vertex ID\n"
            << "  --verify            Compare MPI result against sequential PageRank on rank 0\n"
            << "  --help              Show this help message\n";
    }

    // @brief Parses a whole string as an int.
    // @param s   Text to parse.
    // @param out [out] Parsed value.
    // @return true if s is a complete, in-range integer.
    bool parse_int(const std::string &s, int &out)
    {
        try
        {
            size_t pos = 0;
            long long val = std::stoll(s, &pos);
            if (pos != s.size() || val < std::numeric_limits<int>::min() ||
                val > std::numeric_limits<int>::max())
            {
                return false;
            }
            out = static_cast<int>(val);
            return true;
        }
        catch (...)
        {
            return false;
        }
    }

    // @brief Parses a whole string as an unsigned 64-bit integer.
    // @param s   Text to parse.
    // @param out [out] Parsed value.
    // @return true if s is a complete unsigned integer.
    bool parse_uint64(const std::string &s, uint64_t &out)
    {
        // std::stoull accepts "-1" and silently wraps it to 2^64 - 1.
        if (s.find('-') != std::string::npos)
            return false;
        try
        {
            size_t pos = 0;
            unsigned long long val = std::stoull(s, &pos);
            if (pos != s.size())
            {
                return false;
            }
            out = static_cast<uint64_t>(val);
            return true;
        }
        catch (...)
        {
            return false;
        }
    }

    // @brief Parses a whole string as a finite double.
    // @param s   Text to parse.
    // @param out [out] Parsed value.
    // @return true if s is a complete, finite number.
    bool parse_double(const std::string &s, double &out)
    {
        try
        {
            size_t pos = 0;
            double val = std::stod(s, &pos);
            if (pos != s.size() || !std::isfinite(val))
            {
                return false;
            }
            out = val;
            return true;
        }
        catch (...)
        {
            return false;
        }
    }

    // @brief Parses the command line into cfg. Every rank parses the same argv,
    //        so all ranks reach the same result without communicating.
    // @param argc, argv Command line.
    // @param cfg [out] Parsed options.
    // @param err [out] Error message when parsing fails.
    // @return true on success (including --help), false on an invalid command line.
    bool parse_args(int argc, char **argv, Config &cfg, std::string &err)
    {
        for (int i = 1; i < argc; ++i)
        {
            std::string arg = argv[i];
            // Consumes the token after a flag; sets err if there is none.
            auto need_value = [&](const std::string &flag) -> const char *
            {
                if (i + 1 >= argc)
                {
                    err = "Missing value for " + flag;
                    return nullptr;
                }
                return argv[++i];
            };

            if (arg == "--help" || arg == "-h")
            {
                cfg.show_help = true;
                return true;
            }
            else if (arg == "--input")
            {
                const char *v = need_value(arg);
                if (!v)
                    return false;
                cfg.input_path = v;
            }
            else if (arg == "--output")
            {
                const char *v = need_value(arg);
                if (!v)
                    return false;
                cfg.output_path = v;
            }
            else if (arg == "--generate")
            {
                const char *v = need_value(arg);
                if (!v)
                    return false;
                if (!parse_int(v, cfg.generate_n) || cfg.generate_n <= 0)
                {
                    err = "Invalid value for --generate (expected positive integer)";
                    return false;
                }
            }
            else if (arg == "--avg-degree")
            {
                const char *v = need_value(arg);
                if (!v)
                    return false;
                if (!parse_int(v, cfg.avg_degree) || cfg.avg_degree < 0)
                {
                    err = "Invalid value for --avg-degree (expected non-negative integer)";
                    return false;
                }
            }
            else if (arg == "--seed")
            {
                const char *v = need_value(arg);
                if (!v)
                    return false;
                if (!parse_uint64(v, cfg.seed))
                {
                    err = "Invalid value for --seed (expected unsigned integer)";
                    return false;
                }
            }
            else if (arg == "--vertices")
            {
                const char *v = need_value(arg);
                if (!v)
                    return false;
                if (!parse_int(v, cfg.num_vertices) || cfg.num_vertices <= 0)
                {
                    err = "Invalid value for --vertices (expected positive integer)";
                    return false;
                }
            }
            else if (arg == "--damping")
            {
                const char *v = need_value(arg);
                if (!v)
                    return false;
                // beta = 1 is the untaxed v = Mv of the lecture examples. It is
                // allowed, but may not converge on graphs with spider traps or
                // periodic cycles; --max-iter then stops the run.
                if (!parse_double(v, cfg.damping) || cfg.damping <= 0.0 || cfg.damping > 1.0)
                {
                    err = "Invalid value for --damping (expected 0 < d <= 1)";
                    return false;
                }
            }
            else if (arg == "--tol")
            {
                const char *v = need_value(arg);
                if (!v)
                    return false;
                if (!parse_double(v, cfg.tol) || cfg.tol <= 0.0)
                {
                    err = "Invalid value for --tol (expected positive number)";
                    return false;
                }
            }
            else if (arg == "--max-iter")
            {
                const char *v = need_value(arg);
                if (!v)
                    return false;
                if (!parse_int(v, cfg.max_iter) || cfg.max_iter <= 0)
                {
                    err = "Invalid value for --max-iter (expected positive integer)";
                    return false;
                }
            }
            else if (arg == "--dead-ends")
            {
                const char *v = need_value(arg);
                if (!v)
                    return false;
                const std::string mode = v;
                if (mode == "redistribute")
                {
                    cfg.dead_ends = DeadEndMode::Redistribute;
                }
                else if (mode == "remove")
                {
                    cfg.dead_ends = DeadEndMode::Remove;
                }
                else
                {
                    err = "Invalid value for --dead-ends (expected redistribute or remove)";
                    return false;
                }
            }
            else if (arg == "--top")
            {
                const char *v = need_value(arg);
                if (!v)
                    return false;
                if (!parse_int(v, cfg.top_k) || cfg.top_k < 0)
                {
                    err = "Invalid value for --top (expected non-negative integer)";
                    return false;
                }
            }
            else if (arg == "--strict")
            {
                cfg.strict = true;
            }
            else if (arg == "--verify")
            {
                cfg.verify = true;
            }
            else
            {
                err = "Unknown argument: " + arg;
                return false;
            }
        }

        if (cfg.input_path.empty() && cfg.generate_n == 0)
        {
            err = "Specify either --input <path> or --generate <N>";
            return false;
        }
        if (!cfg.input_path.empty() && cfg.generate_n > 0)
        {
            err = "Cannot use both --input and --generate together";
            return false;
        }
        if (cfg.num_vertices > 0 && cfg.generate_n > 0)
        {
            err = "--vertices applies only to --input (--generate already sets N)";
            return false;
        }
        return true;
    }

    // ============================================================== input parsing

    enum class LineKind
    {
        Skip,
        Edge,
        Malformed
    };

    // @brief Field-separator test for edge lines; '\r' counts as blank so CRLF files parse.
    // @param c Character to test.
    // @return true for space, tab, CR, form feed and vertical tab.
    bool is_blank(char c)
    {
        return c == ' ' || c == '\t' || c == '\r' || c == '\f' || c == '\v';
    }

    // @brief Parses one non-negative decimal vertex ID and advances p past it.
    // @param p         [in/out] Read position.
    // @param e         End of the line.
    // @param val       [out] Parsed value (meaningless if too_large is set).
    // @param too_large [out] Set when the value exceeds kMaxVertexId.
    // @return false if p does not point at a digit.
    bool parse_id(const char *&p, const char *e, long long &val, bool &too_large)
    {
        if (p == e || *p < '0' || *p > '9')
            return false;
        val = 0;
        for (; p != e && *p >= '0' && *p <= '9'; ++p)
        {
            // Stop accumulating once out of range, so long IDs cannot overflow.
            if (val <= kMaxVertexId)
                val = val * 10 + (*p - '0');
        }
        if (val > kMaxVertexId)
            too_large = true;
        return true;
    }

    // @brief Classifies one input line: blank/comment, edge "src dst", or malformed.
    // @param p, e   The line's characters [p, e), without the '\n'.
    // @param src, dst [out] Edge endpoints when the result is LineKind::Edge.
    // @param reason [out] A BadReason when the result is LineKind::Malformed.
    // @return The kind of line.
    // Accepted: optional blanks, two non-negative integers separated by blanks,
    // then optional blanks and an optional '#' comment. Rejected: signs, decimals,
    // a missing destination, extra fields, and IDs above kMaxVertexId.
    LineKind parse_edge_line(const char *p, const char *e, int &src, int &dst, int &reason)
    {
        while (p != e && is_blank(*p))
            ++p;
        if (p == e || *p == '#')
            return LineKind::Skip;

        long long a = 0;
        long long b = 0;
        bool too_large = false;
        reason = kNotTwoIds;
        if (!parse_id(p, e, a, too_large))
            return LineKind::Malformed;
        if (p == e || !is_blank(*p))
            return LineKind::Malformed; // "12x 3" or a lone "5"
        while (p != e && is_blank(*p))
            ++p;
        if (!parse_id(p, e, b, too_large))
            return LineKind::Malformed;
        while (p != e && is_blank(*p))
            ++p;
        if (p != e && *p != '#')
            return LineKind::Malformed; // "1 2 3", "1 2.5"
        if (too_large)
        {
            reason = kIdTooLarge;
            return LineKind::Malformed;
        }
        src = static_cast<int>(a);
        dst = static_cast<int>(b);
        return LineKind::Edge;
    }

    // @brief Human-readable text for a BadReason code.
    // @param reason BadReason value.
    // @return Description of the problem.
    const char *reason_text(long long reason)
    {
        return reason == kIdTooLarge ? "vertex ID too large"
                                     : "expected two non-negative integers 'src dst'";
    }

    // @brief Parses one line and records the edge or the malformed-line sample.
    // @param b, e    The line's characters [b, e).
    // @param line_no 1-based line number in the file (for messages).
    // @param in      [in/out] Accumulated parse results.
    // @return Nothing.
    void consume_line(const char *b, const char *e, long long line_no, ParsedInput &in)
    {
        int src = 0;
        int dst = 0;
        int reason = 0;
        switch (parse_edge_line(b, e, src, dst, reason))
        {
        case LineKind::Skip:
            return;
        case LineKind::Edge:
            in.edges.push_back({src, dst});
            in.max_id = std::max<long long>(in.max_id, std::max(src, dst));
            return;
        case LineKind::Malformed:
            ++in.malformed;
            if (in.bad_samples.size() < 2 * static_cast<size_t>(kMaxBadSamples))
            {
                in.bad_samples.push_back(line_no);
                in.bad_samples.push_back(reason);
            }
            return;
        }
    }

    // @brief Skips a UTF-8 byte-order mark (Windows Notepad adds one) at the start of a file.
    // @param p Start of the file's first line.
    // @param e End of the available bytes.
    // @return p advanced past the BOM if present.
    const char *skip_bom(const char *p, const char *e)
    {
        if (e - p >= 3 && static_cast<unsigned char>(p[0]) == 0xEF &&
            static_cast<unsigned char>(p[1]) == 0xBB && static_cast<unsigned char>(p[2]) == 0xBF)
        {
            return p + 3;
        }
        return p;
    }

    // @brief Reads the edge list in parallel with MPI-IO. Rank r parses every line
    //        whose first byte lies in its byte range [start_r, end_r) of the file.
    // @param ctx  Communicator context.
    // @param path Input file.
    // @return This rank's edges, malformed-line count and samples.
    //
    // The file is cut into P equal byte ranges, and a cut usually falls inside a
    // line. The rule "a line belongs to the rank holding its first byte" settles
    // that: each rank also reads the byte before its range, so it can tell whether
    // its range starts at a new line or in the middle of the previous rank's last
    // line (which it then skips). That previous rank in turn reads past its own
    // range end to finish its last line.
    ParsedInput read_edges_mpiio(const Ctx &ctx, const std::string &path)
    {
        MPI_File fh;
        // MPI_File_open is collective. File errors are returned, not fatal, by default.
        const int rc = MPI_File_open(ctx.comm, path.c_str(), MPI_MODE_RDONLY, MPI_INFO_NULL, &fh);
        try
        {
            require_all(ctx, rc == MPI_SUCCESS, "Failed to open input file: " + path);
        }
        catch (const FatalError &)
        {
            if (rc == MPI_SUCCESS)
                MPI_File_close(&fh);
            throw;
        }

        MPI_Offset file_size = 0;
        MPI_File_get_size(fh, &file_size);

        const MPI_Offset P = ctx.size;
        const MPI_Offset r = ctx.rank;
        const MPI_Offset start = r * (file_size / P) + std::min(r, file_size % P);
        const MPI_Offset end = start + file_size / P + (r < file_size % P ? 1 : 0);
        const MPI_Offset read_from = start > 0 ? start - 1 : 0; // one byte of look-behind
        const long long len = static_cast<long long>(end - read_from);

        std::string buf(static_cast<size_t>(len), '\0');
        // Collective reads let the MPI library merge the ranks' requests into
        // large contiguous file accesses. Every rank must make the same number of
        // calls, so ranks with less data pass a zero count in the last rounds.
        long long my_pieces = (len + kIoPiece - 1) / kIoPiece;
        long long max_pieces = 0;
        MPI_Allreduce(&my_pieces, &max_pieces, 1, MPI_LONG_LONG, MPI_MAX, ctx.comm);
        for (long long k = 0; k < max_pieces; ++k)
        {
            const long long off = std::min(k * kIoPiece, len);
            const int cnt = static_cast<int>(std::min(kIoPiece, len - off));
            MPI_File_read_at_all(fh, read_from + off, &buf[0] + off, cnt, MPI_CHAR,
                                 MPI_STATUS_IGNORE);
        }

        const size_t chunk_begin = start > 0 ? 1 : 0; // index of byte `start` in buf
        const size_t chunk_end = buf.size();          // index of byte `end` in buf

        // Global line numbers for error messages: the line containing byte
        // `start` is numbered 1 + (newlines before `start`), and the newlines
        // before `start` are those of all lower ranks' ranges (an exclusive scan).
        long long my_newlines = std::count(buf.begin() + static_cast<std::ptrdiff_t>(chunk_begin),
                                           buf.end(), '\n');
        long long newlines_before = 0;
        MPI_Exscan(&my_newlines, &newlines_before, 1, MPI_LONG_LONG, MPI_SUM, ctx.comm);
        if (ctx.rank == 0)
            newlines_before = 0; // MPI_Exscan leaves rank 0's result undefined
        long long line_no = newlines_before + 1;

        size_t pos = chunk_begin;
        if (start > 0 && buf[0] != '\n')
        {
            // Our range starts mid-line: that line belongs to the previous rank.
            const size_t nl = buf.find('\n', chunk_begin);
            if (nl == std::string::npos)
            {
                pos = chunk_end; // the whole range lies inside one foreign line
            }
            else
            {
                pos = nl + 1;
                ++line_no;
            }
        }

        ParsedInput in;
        MPI_Offset tail = end; // next file offset to fetch when a line runs past our range
        while (pos < chunk_end)
        {
            size_t nl = buf.find('\n', pos);
            while (nl == std::string::npos && tail < file_size)
            {
                // The last line continues past our range. Only some ranks need
                // this and in different amounts, so it uses independent I/O.
                const size_t old_size = buf.size();
                const int cnt = static_cast<int>(std::min<MPI_Offset>(1 << 16, file_size - tail));
                buf.resize(old_size + static_cast<size_t>(cnt));
                MPI_File_read_at(fh, tail, &buf[old_size], cnt, MPI_CHAR, MPI_STATUS_IGNORE);
                tail += cnt;
                nl = buf.find('\n', old_size);
            }
            const size_t line_end = nl == std::string::npos ? buf.size() : nl;
            const char *b = buf.data() + pos;
            if (pos == 0 && start == 0)
                b = skip_bom(b, buf.data() + line_end);
            consume_line(b, buf.data() + line_end, line_no, in);
            ++line_no;
            pos = line_end + 1;
        }

        MPI_File_close(&fh);
        return in;
    }

    // @brief Reads the whole edge list serially (used only by --verify on rank 0).
    // @param path Input file.
    // @return All edges, malformed-line count and samples.
    ParsedInput read_edges_serial(const std::string &path)
    {
        std::ifstream file(path, std::ios::binary);
        if (!file.is_open())
            throw std::runtime_error("Failed to open input file: " + path);
        ParsedInput in;
        std::string line;
        long long line_no = 0;
        while (std::getline(file, line))
        {
            ++line_no;
            const char *b = line.data();
            const char *e = b + line.size();
            if (line_no == 1)
                b = skip_bom(b, e);
            consume_line(b, e, line_no, in);
        }
        return in;
    }

    // ============================================================== graph generation

    // @brief One step of the splitmix64 generator (Steele, Lea & Flood, 2014).
    // @param state [in/out] Generator state.
    // @return A well-mixed 64-bit pseudo-random value.
    uint64_t splitmix64(uint64_t &state)
    {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    // @brief Generates the out-edges of source vertices [first, last) of the
    //        synthetic graph. Every 50th vertex is a dead end (when n >= 50).
    // @param n, avg_degree, seed Generator parameters.
    // @param first, last         Source vertex range to generate.
    // @param out [out]           Generated edges are appended here.
    // @return Nothing.
    // Each source vertex has its own random stream derived from (seed, src). The
    // graph therefore depends only on (n, avg_degree, seed) and not on how many
    // ranks generate it, so runs with different process counts are comparable.
    void generate_edges(int n, int avg_degree, uint64_t seed, int first, int last,
                        std::vector<Edge> &out)
    {
        const int dangling_stride = (n >= 50) ? 50 : 0;
        out.reserve(out.size() + static_cast<size_t>(last - first) * static_cast<size_t>(avg_degree));
        for (int src = first; src < last; ++src)
        {
            if (dangling_stride > 0 && (src % dangling_stride) == dangling_stride - 1)
            {
                continue;
            }
            uint64_t state = seed ^ (0xD1B54A32D192ED03ULL * (static_cast<uint64_t>(src) + 1));
            for (int k = 0; k < avg_degree; ++k)
            {
                // Modulo bias is below n / 2^64, negligible for a test generator.
                int dst = static_cast<int>(splitmix64(state) % static_cast<uint64_t>(n));
                if (dst == src && n > 1)
                {
                    dst = (dst + 1) % n;
                }
                out.push_back({src, dst});
            }
        }
    }

    // ============================================================== distributed graph build

    // @brief Sorts edges by (dst, src) and removes duplicates.
    // @param edges [in/out] Edge list.
    // @return Nothing.
    void sort_unique_by_dst(std::vector<Edge> &edges)
    {
        std::sort(edges.begin(), edges.end(), [](const Edge &a, const Edge &b)
                  { return a.dst != b.dst ? a.dst < b.dst : a.src < b.src; });
        edges.erase(std::unique(edges.begin(), edges.end(),
                                [](const Edge &a, const Edge &b)
                                {
                                    return a.src == b.src && a.dst == b.dst;
                                }),
                    edges.end());
    }

    // @brief Chooses contiguous vertex ranges, one per rank, with roughly equal
    //        work, where vertex v costs in_degree(v) + 1 (its in-edges plus its own update).
    // @param ctx     Communicator context.
    // @param n       Global vertex count.
    // @param edges   This rank's edges, sorted by destination.
    // @param scratch [scratch] n ints, overwritten.
    // @return start[0..P]: rank p owns vertices [start[p], start[p+1]).
    //
    // Balancing by vertex count alone fails on skewed graphs: the rank owning a
    // hub with millions of in-links does most of the work. Here the weights are
    // summed per uniform block with Reduce_scatter, an Exscan gives each rank the
    // global prefix weight of its block, and boundary b_p becomes the number of
    // vertices whose prefix weight is below p * W / P. Each rank counts that for
    // its own block, and one Allreduce adds the counts up.
    std::vector<int> edge_balanced_partition(const Ctx &ctx, int n, const std::vector<Edge> &edges,
                                             std::vector<int> &scratch)
    {
        const int P = ctx.size;
        std::vector<int> ucounts;
        std::vector<int> udispls;
        uniform_blocks(n, P, ucounts, udispls);

        std::fill(scratch.begin(), scratch.end(), 0);
        for (const Edge &e : edges)
            ++scratch[e.dst];
        // Reduce_scatter sums the per-rank histograms and hands each rank only its
        // own block: half the traffic of an Allreduce, and no rank stores all n sums.
        std::vector<int> indeg(ucounts[ctx.rank]);
        MPI_Reduce_scatter(scratch.data(), mpi_buf(indeg), ucounts.data(), MPI_INT, MPI_SUM, ctx.comm);

        long long local_w = 0;
        for (int d : indeg)
            local_w += static_cast<long long>(d) + 1;
        long long prefix = 0;
        MPI_Exscan(&local_w, &prefix, 1, MPI_LONG_LONG, MPI_SUM, ctx.comm);
        if (ctx.rank == 0)
            prefix = 0;
        long long total_w = 0;
        MPI_Allreduce(&local_w, &total_w, 1, MPI_LONG_LONG, MPI_SUM, ctx.comm);

        // below[p] = number of vertices v with cum(v) < target(p), where cum(v) is
        // the total weight of all vertices before v. A vertex with prefix c counts
        // towards every p whose target exceeds c; those p form a suffix [p0, P), so
        // a difference array records it in O(1).
        auto target = [&](int p)
        { return total_w * p / P; };
        std::vector<long long> below(P + 1, 0);
        int p0 = 1;
        long long c = prefix;
        for (int d : indeg)
        {
            while (p0 < P && target(p0) <= c)
                ++p0;
            if (p0 < P)
                ++below[p0];
            c += static_cast<long long>(d) + 1;
        }
        for (int p = 1; p < P; ++p)
            below[p] += below[p - 1];
        std::vector<long long> global_below(P + 1, 0);
        MPI_Allreduce(below.data(), global_below.data(), P + 1, MPI_LONG_LONG, MPI_SUM, ctx.comm);

        std::vector<int> start(P + 1, 0);
        for (int p = 1; p < P; ++p)
            start[p] = static_cast<int>(global_below[p]);
        start[P] = n;
        return start;
    }

    // @brief Builds this rank's slice of the graph from edges scattered over all ranks.
    // @param ctx   Communicator context.
    // @param n     Global vertex count.
    // @param edges [consumed] This rank's raw edges (any destinations); freed on return.
    // @param stats [out] Global graph statistics (identical on all ranks).
    // @return The local graph slice.
    LocalGraph build_distributed_graph(const Ctx &ctx, int n, std::vector<Edge> &edges,
                                       GraphStats &stats)
    {
        const int P = ctx.size;
        long long raw_local = static_cast<long long>(edges.size());

        // Local deduplication first: it shrinks the exchange and sorts the edges
        // by destination, which both the partitioner and the bucketing need.
        sort_unique_by_dst(edges);

        std::vector<int> scratch(static_cast<size_t>(n), 0);
        const std::vector<int> start = edge_balanced_partition(ctx, n, edges, scratch);

        LocalGraph g;
        g.n = n;
        g.first = start[ctx.rank];
        g.local_n = start[ctx.rank + 1] - start[ctx.rank];
        g.counts.resize(P);
        g.displs.resize(P);
        for (int p = 0; p < P; ++p)
        {
            g.counts[p] = start[p + 1] - start[p];
            g.displs[p] = start[p];
        }

        // Send each edge to the owner of its destination. The edges are sorted by
        // destination and the ownership ranges are contiguous, so each target's
        // edges already form one contiguous run that MPI can send without copying.
        const long long kMaxInts = std::numeric_limits<int>::max();
        require_all(ctx, 2LL * static_cast<long long>(edges.size()) <= kMaxInts,
                    "too many edges on one rank for int MPI counts");
        std::vector<int> sendcounts(P, 0);
        std::vector<int> sdispls(P, 0);
        size_t idx = 0;
        for (int p = 0; p < P; ++p)
        {
            const size_t begin = idx;
            while (idx < edges.size() && edges[idx].dst < start[p + 1])
                ++idx;
            sendcounts[p] = static_cast<int>(2 * (idx - begin)); // 2 ints per edge
            sdispls[p] = static_cast<int>(2 * begin);
        }
        std::vector<int> recvcounts(P, 0);
        MPI_Alltoall(sendcounts.data(), 1, MPI_INT, recvcounts.data(), 1, MPI_INT, ctx.comm);
        long long recv_total = 0;
        for (int c : recvcounts)
            recv_total += c;
        require_all(ctx, recv_total <= kMaxInts, "too many edges on one rank for int MPI counts");
        std::vector<int> rdispls(P, 0);
        for (int p = 1; p < P; ++p)
            rdispls[p] = rdispls[p - 1] + recvcounts[p - 1];

        std::vector<Edge> mine(static_cast<size_t>(recv_total / 2));
        MPI_Alltoallv(mpi_buf(edges), sendcounts.data(), sdispls.data(), MPI_INT, mpi_buf(mine),
                      recvcounts.data(), rdispls.data(), MPI_INT, ctx.comm);
        std::vector<Edge>().swap(edges); // free the raw edges

        // Every copy of an edge now sits on the same rank (the destination's
        // owner), so a local sort + unique completes the global deduplication.
        sort_unique_by_dst(mine);

        // Incoming CSR. The sort order (dst, src) is the same order the sequential
        // reference uses, so the per-row sums are added up in the same order.
        g.row_ptr.assign(static_cast<size_t>(g.local_n) + 1, 0);
        for (const Edge &e : mine)
            ++g.row_ptr[e.dst - g.first + 1];
        for (int i = 0; i < g.local_n; ++i)
            g.row_ptr[i + 1] += g.row_ptr[i];
        g.col_idx.resize(mine.size());
        for (size_t k = 0; k < mine.size(); ++k)
            g.col_idx[k] = mine[k].src;

        // Out-degrees: count the sources of local (deduplicated) edges, then sum the
        // counts across ranks and deliver each owner only its own slice.
        std::fill(scratch.begin(), scratch.end(), 0);
        long long self_loops = 0;
        for (const Edge &e : mine)
        {
            ++scratch[e.src];
            if (e.src == e.dst)
                ++self_loops;
        }
        g.out_degree.assign(static_cast<size_t>(g.local_n), 0);
        MPI_Reduce_scatter(scratch.data(), mpi_buf(g.out_degree), g.counts.data(), MPI_INT, MPI_SUM,
                           ctx.comm);

        long long dangling = 0;
        long long no_in = 0;
        long long isolated = 0;
        for (int i = 0; i < g.local_n; ++i)
        {
            const bool no_out = g.out_degree[i] == 0;
            const bool no_inl = g.row_ptr[i + 1] == g.row_ptr[i];
            dangling += no_out;
            no_in += no_inl;
            isolated += (no_out && no_inl);
        }
        const long long local_e = static_cast<long long>(mine.size());
        // One reduction for all counters instead of one per counter. The min of
        // the edge count is taken as the max of its negation, so MAX works for both.
        long long sums_in[6] = {raw_local, local_e, self_loops, dangling, no_in, isolated};
        long long sums_out[6];
        MPI_Allreduce(sums_in, sums_out, 6, MPI_LONG_LONG, MPI_SUM, ctx.comm);
        long long mm_in[2] = {local_e, -local_e};
        long long mm_out[2];
        MPI_Allreduce(mm_in, mm_out, 2, MPI_LONG_LONG, MPI_MAX, ctx.comm);
        stats.raw_edges = sums_out[0];
        stats.unique_edges = sums_out[1];
        stats.self_loops = sums_out[2];
        stats.dangling = sums_out[3];
        stats.no_in_links = sums_out[4];
        stats.isolated = sums_out[5];
        stats.max_local_edges = mm_out[0];
        stats.min_local_edges = -mm_out[1];
        return g;
    }

    // ============================================================== PageRank

    // @brief Damped power iteration over the active vertices of the distributed graph.
    // @param ctx      Communicator context.
    // @param g        Local graph slice.
    // @param deg      Out-degree that splits each owned vertex's rank among its links
    //                 (full-graph degree, or core degree in remove mode).
    // @param active   1 for owned vertices that take part, 0 for vertices outside the
    //                 core in remove mode; inactive vertices keep rank 0.
    // @param n_active Global number of active vertices (the teleport target count n).
    // @param beta     Damping factor.
    // @param tol      Stop when the L1 change of one iteration is below tol.
    // @param max_iter Iteration cap.
    // @param rank_local [out] Ranks of the owned vertices.
    // @return Iteration count, final L1 change and whether tol was reached.
    //
    // Per iteration each rank computes, for its owned vertices v,
    //   v' = (1-beta)/n + beta*D/n + beta * sum over in-edges (u -> v) of contrib[u]
    // where contrib[u] = v[u] / outdeg(u) and D is the total rank of dead ends.
    // The beta*D/n term redistributes the dead ends' rank evenly, so the vector
    // keeps summing to 1. In remove mode the core has no dead ends and D = 0.
    IterResult power_iterate(const Ctx &ctx, const LocalGraph &g, const std::vector<int> &deg,
                             const std::vector<char> &active, long long n_active, double beta,
                             double tol, int max_iter, std::vector<double> &rank_local)
    {
        const int ln = g.local_n;
        const double inv_n = 1.0 / static_cast<double>(n_active);
        rank_local.assign(static_cast<size_t>(ln), 0.0);
        // Exchanging contrib = rank / outdeg, rather than the rank, moves the
        // division out of the edge loop (n divisions instead of E) and means no
        // rank needs the other ranks' out-degrees.
        std::vector<double> my_contrib(static_cast<size_t>(ln), 0.0);
        std::vector<double> contrib(static_cast<size_t>(g.n), 0.0);

        double dangling_local = 0.0;
        for (int i = 0; i < ln; ++i)
        {
            if (!active[i])
                continue;
            rank_local[i] = inv_n;
            if (deg[i] > 0)
            {
                my_contrib[i] = inv_n / deg[i];
            }
            else
            {
                dangling_local += inv_n;
            }
        }
        double dangling = 0.0;
        MPI_Allreduce(&dangling_local, &dangling, 1, MPI_DOUBLE, MPI_SUM, ctx.comm);
        // Row-wise 1D partitioning: a rank's rows reference arbitrary source
        // vertices, so every rank needs the whole contribution vector.
        MPI_Allgatherv(mpi_buf(my_contrib), ln, MPI_DOUBLE, contrib.data(), g.counts.data(),
                       g.displs.data(), MPI_DOUBLE, ctx.comm);

        IterResult res;
        for (int it = 0; it < max_iter; ++it)
        {
            const double base = (1.0 - beta) * inv_n + beta * dangling * inv_n;
            double local[2] = {0.0, 0.0}; // {L1 change, dead-end mass of the new vector}
            for (int i = 0; i < ln; ++i)
            {
                if (!active[i])
                    continue;
                double sum = 0.0;
                for (int e = g.row_ptr[i]; e < g.row_ptr[i + 1]; ++e)
                {
                    sum += contrib[g.col_idx[e]];
                }
                const double val = base + beta * sum;
                local[0] += std::fabs(val - rank_local[i]);
                // Overwriting rank_local in place is safe: the loop reads only the
                // previous iteration's contrib vector, never rank_local.
                rank_local[i] = val;
                if (deg[i] > 0)
                {
                    my_contrib[i] = val / deg[i];
                }
                else
                {
                    local[1] += val;
                }
            }
            // One fused reduction gives both the convergence test and the next
            // iteration's dead-end mass, which halves the latency-bound collectives.
            double global[2];
            MPI_Allreduce(local, global, 2, MPI_DOUBLE, MPI_SUM, ctx.comm);
            res.iters = it + 1;
            res.diff = global[0];
            dangling = global[1];
            // An L1 tolerance rather than exact equality: floating-point iterates
            // need not ever repeat exactly.
            if (global[0] < tol)
            {
                res.converged = true;
                break; // the final ranks are local; no last Allgatherv needed
            }
            MPI_Allgatherv(mpi_buf(my_contrib), ln, MPI_DOUBLE, contrib.data(), g.counts.data(),
                           g.displs.data(), MPI_DOUBLE, ctx.comm);
        }
        return res;
    }

    // @brief Remove step of "remove, solve, restore": repeatedly removes vertices
    //        whose remaining out-degree is 0, together with their in-edges.
    // @param ctx      Communicator context.
    // @param g        Local graph slice.
    // @param removed_round [out] Per owned vertex: the round it was removed in, or -1 if it is in the core.
    // @param core_deg [out] Per owned vertex: its out-degree inside the core.
    // @return Number of peeling rounds (0 if the graph has no dead ends).
    //
    // Removing a vertex lowers the out-degree of its predecessors, and those
    // predecessors are owned by arbitrary ranks. Each round, the decrements are
    // counted in an n-length array and Reduce_scatter delivers each owner the
    // total for its vertices. The rounds themselves are sequential: round k+1's
    // dead ends are not known until round k has been applied.
    int peel_dead_ends(const Ctx &ctx, const LocalGraph &g, std::vector<int> &removed_round,
                       std::vector<int> &core_deg)
    {
        const int ln = g.local_n;
        core_deg = g.out_degree;
        removed_round.assign(static_cast<size_t>(ln), -1);
        std::vector<int> scratch(static_cast<size_t>(g.n), 0);
        std::vector<int> dec(static_cast<size_t>(ln), 0);
        std::vector<int> touched; // scratch entries to reset; avoids an O(n) clear per round
        std::vector<int> newly;

        for (int round = 0;; ++round)
        {
            newly.clear();
            for (int i = 0; i < ln; ++i)
            {
                if (removed_round[i] < 0 && core_deg[i] == 0)
                {
                    removed_round[i] = round;
                    newly.push_back(i);
                }
            }
            long long cnt = static_cast<long long>(newly.size());
            long long total = 0;
            MPI_Allreduce(&cnt, &total, 1, MPI_LONG_LONG, MPI_SUM, ctx.comm);
            if (total == 0)
                return round;

            for (int i : newly)
            {
                for (int e = g.row_ptr[i]; e < g.row_ptr[i + 1]; ++e)
                {
                    const int s = g.col_idx[e];
                    if (scratch[s]++ == 0)
                        touched.push_back(s);
                }
            }
            MPI_Reduce_scatter(scratch.data(), mpi_buf(dec), g.counts.data(), MPI_INT, MPI_SUM,
                               ctx.comm);
            for (int i = 0; i < ln; ++i)
                core_deg[i] -= dec[i];
            for (int s : touched)
                scratch[s] = 0;
            touched.clear();
        }
    }

    // @brief Restore step of "remove, solve, restore": gives peeled vertices their
    //        rank in reverse removal order, PR(x) = sum over p -> x of PR(p) / outdeg(p),
    //        where outdeg is the out-degree in the original graph (lecture 26).
    // @param ctx           Communicator context.
    // @param g             Local graph slice.
    // @param removed_round Removal round per owned vertex (-1 = core).
    // @param rounds        Number of peeling rounds.
    // @param rank_local    [in/out] Core ranks in, all ranks out.
    // @return Nothing.
    // A vertex removed in round k has predecessors only in the core or in rounds
    // after k (a predecessor still had x as an out-link when x was removed, so
    // it was not yet a dead end). Restoring rounds from last to first therefore
    // always finds the predecessors' ranks already known, and all vertices of one
    // round can be restored in parallel after one Allgatherv.
    void restore_dead_ends(const Ctx &ctx, const LocalGraph &g, const std::vector<int> &removed_round,
                           int rounds, std::vector<double> &rank_local)
    {
        const int ln = g.local_n;
        std::vector<double> my_contrib(static_cast<size_t>(ln), 0.0);
        std::vector<double> contrib(static_cast<size_t>(g.n), 0.0);
        for (int r = rounds - 1; r >= 0; --r)
        {
            // Not-yet-restored vertices still hold rank 0, so they contribute 0.
            for (int i = 0; i < ln; ++i)
            {
                my_contrib[i] = g.out_degree[i] > 0 ? rank_local[i] / g.out_degree[i] : 0.0;
            }
            MPI_Allgatherv(mpi_buf(my_contrib), ln, MPI_DOUBLE, contrib.data(), g.counts.data(),
                           g.displs.data(), MPI_DOUBLE, ctx.comm);
            for (int i = 0; i < ln; ++i)
            {
                if (removed_round[i] != r)
                    continue;
                double sum = 0.0;
                for (int e = g.row_ptr[i]; e < g.row_ptr[i + 1]; ++e)
                    sum += contrib[g.col_idx[e]];
                rank_local[i] = sum;
            }
        }
    }

    // ============================================================== output

    // @brief Writes "<vertex_id> <rank>" lines, sorted by vertex ID, with collective MPI-IO.
    // @param ctx        Communicator context.
    // @param path       Output file.
    // @param g          Local graph slice (for the owned vertex range).
    // @param rank_local Ranks of the owned vertices.
    // @return Nothing; throws FatalError on every rank if the file cannot be opened.
    // Every rank formats its own lines. An exclusive scan of the byte lengths gives
    // each rank its file offset, and ownership ranges ascend with rank, so the file
    // comes out sorted by ID without any gather on rank 0.
    void write_ranks_mpiio(const Ctx &ctx, const std::string &path, const LocalGraph &g,
                           const std::vector<double> &rank_local)
    {
        std::string out;
        out.reserve(static_cast<size_t>(g.local_n) * 28);
        char line[64];
        for (int i = 0; i < g.local_n; ++i)
        {
            // %.15g keeps 15 significant digits; a fixed number of decimals would
            // lose precision for ranks around 1/n on large graphs.
            const int len = std::snprintf(line, sizeof line, "%d %.15g\n", g.first + i, rank_local[i]);
            out.append(line, static_cast<size_t>(len));
        }
        long long my_len = static_cast<long long>(out.size());
        long long offset = 0;
        MPI_Exscan(&my_len, &offset, 1, MPI_LONG_LONG, MPI_SUM, ctx.comm);
        if (ctx.rank == 0)
            offset = 0;

        MPI_File fh;
        const int rc = MPI_File_open(ctx.comm, path.c_str(), MPI_MODE_CREATE | MPI_MODE_WRONLY,
                                     MPI_INFO_NULL, &fh);
        try
        {
            require_all(ctx, rc == MPI_SUCCESS, "Failed to write output file: " + path);
        }
        catch (const FatalError &)
        {
            if (rc == MPI_SUCCESS)
                MPI_File_close(&fh);
            throw;
        }
        MPI_File_set_size(fh, 0); // truncate an older, longer file (collective)

        long long my_pieces = (my_len + kIoPiece - 1) / kIoPiece;
        long long max_pieces = 0;
        MPI_Allreduce(&my_pieces, &max_pieces, 1, MPI_LONG_LONG, MPI_MAX, ctx.comm);
        for (long long k = 0; k < max_pieces; ++k)
        {
            const long long off = std::min(k * kIoPiece, my_len);
            const int cnt = static_cast<int>(std::min(kIoPiece, my_len - off));
            MPI_File_write_at_all(fh, offset + off, out.data() + off, cnt, MPI_CHAR,
                                  MPI_STATUS_IGNORE);
        }
        MPI_File_close(&fh);
    }

    // @brief Finds the k highest-ranked vertices without collecting the full vector.
    // @param ctx        Communicator context.
    // @param g          Local graph slice.
    // @param rank_local Ranks of the owned vertices.
    // @param k          Number of vertices wanted.
    // @return On rank 0: up to k (vertex, rank) pairs, best first, ties by lower ID. Empty elsewhere.
    // Any global top-k vertex is also in its owner's local top-k, so gathering
    // k candidates per rank (k*P values) is enough.
    std::vector<std::pair<int, double>> global_top_k(const Ctx &ctx, const LocalGraph &g,
                                                     const std::vector<double> &rank_local, int k)
    {
        auto better = [](const std::pair<int, double> &a, const std::pair<int, double> &b)
        {
            return a.second != b.second ? a.second > b.second : a.first < b.first;
        };
        std::vector<std::pair<int, double>> local(static_cast<size_t>(g.local_n));
        for (int i = 0; i < g.local_n; ++i)
            local[i] = {g.first + i, rank_local[i]};
        const size_t m = std::min(local.size(), static_cast<size_t>(k));
        std::partial_sort(local.begin(), local.begin() + static_cast<std::ptrdiff_t>(m), local.end(),
                          better);

        // Pack (id, rank) as doubles: IDs below 2^31 are exact in a double. id = -1 marks padding.
        std::vector<double> send(2 * static_cast<size_t>(k), -1.0);
        for (size_t j = 0; j < m; ++j)
        {
            send[2 * j] = local[j].first;
            send[2 * j + 1] = local[j].second;
        }
        std::vector<double> recv(ctx.rank == 0 ? send.size() * static_cast<size_t>(ctx.size) : 0);
        MPI_Gather(send.data(), 2 * k, MPI_DOUBLE, mpi_buf(recv), 2 * k, MPI_DOUBLE, 0, ctx.comm);

        std::vector<std::pair<int, double>> top;
        if (ctx.rank != 0)
            return top;
        for (size_t j = 0; j + 1 < recv.size(); j += 2)
        {
            if (recv[j] >= 0.0)
                top.emplace_back(static_cast<int>(recv[j]), recv[j + 1]);
        }
        std::sort(top.begin(), top.end(), better);
        if (top.size() > static_cast<size_t>(k))
            top.resize(static_cast<size_t>(k));
        return top;
    }

    // ============================================================== sequential reference (--verify)

    // @brief Builds a sequential incoming-edge CSR from an edge list.
    // @param num_vertices Vertex count.
    // @param edges        [in/out] Edges; sorted and deduplicated in place.
    // @return The CSR graph.
    CSRGraph build_incoming_csr(int num_vertices, std::vector<Edge> &edges)
    {
        // Same order as the distributed build: by destination, then source.
        sort_unique_by_dst(edges);

        if (edges.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
        {
            throw std::runtime_error("Number of edges exceeds int range in sequential reference");
        }

        CSRGraph g;
        g.num_vertices = num_vertices;
        g.num_edges = static_cast<int>(edges.size());
        g.out_degree.assign(static_cast<size_t>(num_vertices), 0);
        g.row_ptr.assign(static_cast<size_t>(num_vertices) + 1, 0);
        for (const Edge &e : edges)
        {
            ++g.out_degree[e.src];
            ++g.row_ptr[e.dst + 1];
        }
        for (int v = 0; v < num_vertices; ++v)
            g.row_ptr[v + 1] += g.row_ptr[v];
        g.col_idx.resize(edges.size());
        for (size_t k = 0; k < edges.size(); ++k)
            g.col_idx[k] = edges[k].src;
        return g;
    }

    // @brief Sequential PageRank with dead-end mass redistributed to all vertices.
    // @param g          Graph.
    // @param damping    Damping factor beta.
    // @param tol        L1 tolerance (pass 0 to run exactly max_iter iterations).
    // @param max_iter   Iteration cap.
    // @param out_iters  [out] Iterations performed.
    // @param out_diff   [out] Final L1 change.
    // @return Rank vector.
    std::vector<double> sequential_pagerank(const CSRGraph &g, double damping, double tol,
                                            int max_iter, int &out_iters, double &out_diff)
    {
        const int n = g.num_vertices;
        std::vector<double> rank_vec(static_cast<size_t>(n), 1.0 / static_cast<double>(n));
        std::vector<double> next_vec(static_cast<size_t>(n), 0.0);

        out_iters = 0;
        out_diff = 0.0;

        for (int iter = 0; iter < max_iter; ++iter)
        {
            double dangling_sum = 0.0;
            for (int v = 0; v < n; ++v)
            {
                if (g.out_degree[v] == 0)
                {
                    dangling_sum += rank_vec[v];
                }
            }

            const double base = (1.0 - damping) / static_cast<double>(n) +
                                damping * (dangling_sum / static_cast<double>(n));

            double diff = 0.0;
            for (int dst = 0; dst < n; ++dst)
            {
                double sum = 0.0;
                for (int e = g.row_ptr[dst]; e < g.row_ptr[dst + 1]; ++e)
                {
                    int src = g.col_idx[e];
                    sum += rank_vec[src] / static_cast<double>(g.out_degree[src]);
                }
                next_vec[dst] = base + damping * sum;
                diff += std::fabs(next_vec[dst] - rank_vec[dst]);
            }

            rank_vec.swap(next_vec);
            out_iters = iter + 1;
            out_diff = diff;

            if (diff < tol)
            {
                break;
            }
        }

        return rank_vec;
    }

    // @brief Sequential "remove, solve, restore" (lecture 26), written independently
    //        of the distributed version: queue-based peeling, then restoration in
    //        exact reverse removal order.
    // @param g        Graph.
    // @param damping  Damping factor for the core solve.
    // @param iters    Number of core iterations (the MPI run's count, for a like-for-like comparison).
    // @return Rank vector, or an empty vector if no core remains.
    std::vector<double> sequential_remove_solve_restore(const CSRGraph &g, double damping, int iters)
    {
        const int n = g.num_vertices;
        std::vector<int> deg = g.out_degree;
        std::vector<char> removed(static_cast<size_t>(n), 0);
        std::vector<int> order; // removal order
        for (int v = 0; v < n; ++v)
        {
            if (deg[v] == 0)
            {
                removed[v] = 1;
                order.push_back(v);
            }
        }
        for (size_t head = 0; head < order.size(); ++head)
        {
            const int v = order[head];
            for (int e = g.row_ptr[v]; e < g.row_ptr[v + 1]; ++e)
            {
                const int u = g.col_idx[e];
                if (!removed[u] && --deg[u] == 0)
                {
                    removed[u] = 1;
                    order.push_back(u);
                }
            }
        }
        const int n_core = n - static_cast<int>(order.size());
        if (n_core == 0)
            return {};

        std::vector<double> r(static_cast<size_t>(n), 0.0);
        std::vector<double> next(static_cast<size_t>(n), 0.0);
        for (int v = 0; v < n; ++v)
            r[v] = removed[v] ? 0.0 : 1.0 / n_core;
        for (int it = 0; it < iters; ++it)
        {
            for (int v = 0; v < n; ++v)
            {
                if (removed[v])
                    continue;
                double sum = 0.0;
                for (int e = g.row_ptr[v]; e < g.row_ptr[v + 1]; ++e)
                {
                    const int u = g.col_idx[e];
                    sum += r[u] / deg[u]; // u is in the core, deg[u] = core out-degree >= 1
                }
                next[v] = (1.0 - damping) / n_core + damping * sum;
            }
            for (int v = 0; v < n; ++v)
            {
                if (!removed[v])
                    r[v] = next[v];
            }
        }
        for (auto it = order.rbegin(); it != order.rend(); ++it)
        {
            const int x = *it;
            double sum = 0.0;
            for (int e = g.row_ptr[x]; e < g.row_ptr[x + 1]; ++e)
            {
                const int p = g.col_idx[e];
                sum += r[p] / g.out_degree[p]; // original out-degree, as on the slides
            }
            r[x] = sum;
        }
        return r;
    }

    // ============================================================== driver

    // @brief Runs the whole program on every rank.
    // @param ctx Communicator context.
    // @param cfg Parsed options.
    // @return Process exit code (identical on all ranks).
    int run(const Ctx &ctx, const Config &cfg)
    {
        double t_read = 0.0;
        double t_build = 0.0;
        double t_rank = 0.0;
        double t_write = 0.0;

        // ---------------------------------------------------------- 1. read / generate
        double t0 = MPI_Wtime();
        std::vector<Edge> edges;
        long long malformed = 0;
        int n = 0;
        if (!cfg.input_path.empty())
        {
            ParsedInput in = read_edges_mpiio(ctx, cfg.input_path);
            edges.swap(in.edges);

            MPI_Allreduce(&in.malformed, &malformed, 1, MPI_LONG_LONG, MPI_SUM, ctx.comm);
            if (malformed > 0)
            {
                // Gather each rank's first few bad lines so rank 0 can name the earliest ones.
                std::vector<long long> mine(2 * kMaxBadSamples, -1);
                std::copy(in.bad_samples.begin(), in.bad_samples.end(), mine.begin());
                std::vector<long long> all(ctx.rank == 0 ? mine.size() * ctx.size : 0);
                MPI_Gather(mine.data(), 2 * kMaxBadSamples, MPI_LONG_LONG, mpi_buf(all),
                           2 * kMaxBadSamples, MPI_LONG_LONG, 0, ctx.comm);
                if (ctx.rank == 0)
                {
                    std::vector<std::pair<long long, long long>> samples;
                    for (size_t j = 0; j + 1 < all.size(); j += 2)
                    {
                        if (all[j] >= 0)
                            samples.emplace_back(all[j], all[j + 1]);
                    }
                    std::sort(samples.begin(), samples.end());
                    if (cfg.strict)
                    {
                        std::cerr << "Error: malformed input at line " << samples[0].first << " ("
                                  << reason_text(samples[0].second) << "); rerun without --strict"
                                  << " to skip malformed lines\n";
                    }
                    else
                    {
                        std::cerr << "Warning: skipped " << malformed << " malformed line(s):\n";
                        for (size_t j = 0; j < samples.size() && j < kMaxBadSamples; ++j)
                        {
                            std::cerr << "  line " << samples[j].first << ": "
                                      << reason_text(samples[j].second) << "\n";
                        }
                    }
                }
                if (cfg.strict)
                    throw FatalError();
            }

            long long max_id = -1;
            MPI_Allreduce(&in.max_id, &max_id, 1, MPI_LONG_LONG, MPI_MAX, ctx.comm);
            if (cfg.num_vertices > 0 && max_id >= cfg.num_vertices)
            {
                fail_all(ctx, "input contains vertex ID " + std::to_string(max_id) +
                                  " but --vertices is " + std::to_string(cfg.num_vertices));
            }
            n = static_cast<int>(std::max<long long>(max_id + 1, cfg.num_vertices));
        }
        else
        {
            n = cfg.generate_n;
            std::vector<int> c;
            std::vector<int> d;
            uniform_blocks(n, ctx.size, c, d);
            generate_edges(n, cfg.avg_degree, cfg.seed, d[ctx.rank], d[ctx.rank] + c[ctx.rank], edges);
        }
        if (n == 0)
        {
            fail_all(ctx, "graph is empty: the input has no valid edges (use --vertices N to "
                          "declare a graph of isolated vertices)");
        }
        t_read = MPI_Wtime() - t0;

        // ---------------------------------------------------------- 2. build
        t0 = MPI_Wtime();
        GraphStats stats;
        LocalGraph g = build_distributed_graph(ctx, n, edges, stats);
        t_build = MPI_Wtime() - t0;

        // ---------------------------------------------------------- 3. PageRank
        t0 = MPI_Wtime();
        std::vector<double> rank_local;
        IterResult res;
        int peel_rounds = 0;
        long long n_core = n;
        if (cfg.dead_ends == DeadEndMode::Redistribute)
        {
            const std::vector<char> all_active(static_cast<size_t>(g.local_n), 1);
            res = power_iterate(ctx, g, g.out_degree, all_active, n, cfg.damping, cfg.tol,
                                cfg.max_iter, rank_local);
        }
        else
        {
            std::vector<int> removed_round;
            std::vector<int> core_deg;
            peel_rounds = peel_dead_ends(ctx, g, removed_round, core_deg);
            std::vector<char> core(static_cast<size_t>(g.local_n), 0);
            long long local_core = 0;
            for (int i = 0; i < g.local_n; ++i)
            {
                core[i] = removed_round[i] < 0;
                local_core += core[i];
            }
            MPI_Allreduce(&local_core, &n_core, 1, MPI_LONG_LONG, MPI_SUM, ctx.comm);
            if (n_core == 0)
            {
                fail_all(ctx, "--dead-ends remove: peeling removed every vertex (the graph has no "
                              "cycle), so no core is left to solve; use --dead-ends redistribute");
            }
            res = power_iterate(ctx, g, core_deg, core, n_core, cfg.damping, cfg.tol, cfg.max_iter,
                                rank_local);
            restore_dead_ends(ctx, g, removed_round, peel_rounds, rank_local);
        }
        double local_sum = std::accumulate(rank_local.begin(), rank_local.end(), 0.0);
        double rank_sum = 0.0;
        MPI_Allreduce(&local_sum, &rank_sum, 1, MPI_DOUBLE, MPI_SUM, ctx.comm);
        t_rank = MPI_Wtime() - t0;

        // ---------------------------------------------------------- 4. output
        std::vector<std::pair<int, double>> top;
        if (cfg.top_k > 0)
            top = global_top_k(ctx, g, rank_local, std::min(cfg.top_k, n));

        t0 = MPI_Wtime();
        if (!cfg.output_path.empty())
            write_ranks_mpiio(ctx, cfg.output_path, g, rank_local);
        t_write = MPI_Wtime() - t0;

        // A phase takes as long as its slowest rank.
        double t_local[4] = {t_read, t_build, t_rank, t_write};
        double t_max[4];
        MPI_Allreduce(t_local, t_max, 4, MPI_DOUBLE, MPI_MAX, ctx.comm);

        if (ctx.rank == 0)
        {
            std::cout << std::fixed;
            std::cout << "PageRank (MPI)\n";
            std::cout << "  Vertices        : " << n << "\n";
            std::cout << "  Edges           : " << stats.unique_edges << " ("
                      << (stats.raw_edges - stats.unique_edges) << " duplicates removed)\n";
            std::cout << "  Self-loops      : " << stats.self_loops << "\n";
            std::cout << "  Dangling nodes  : " << stats.dangling << "\n";
            std::cout << "  No in-links     : " << stats.no_in_links << " (isolated: "
                      << stats.isolated << ")\n";
            if (!cfg.input_path.empty())
            {
                std::cout << "  Malformed lines : " << malformed << " skipped\n";
            }
            std::cout << "  MPI ranks       : " << ctx.size << "\n";
            std::cout << "  Edges per rank  : min " << stats.min_local_edges << ", max "
                      << stats.max_local_edges << "\n";
            if (cfg.dead_ends == DeadEndMode::Redistribute)
            {
                std::cout << "  Dead ends       : redistributed over all vertices\n";
            }
            else
            {
                std::cout << "  Dead ends       : removed " << (n - n_core) << " vertices in "
                          << peel_rounds << " round(s), core " << n_core << ", then restored\n";
            }
            std::cout << "  Damping         : " << std::setprecision(4) << cfg.damping << "\n";
            std::cout << "  Iterations      : " << res.iters << " / " << cfg.max_iter
                      << (res.converged ? " (converged)" : " (NOT converged)") << "\n";
            std::cout << "  Final L1 diff   : " << std::scientific << std::setprecision(6)
                      << res.diff << "\n";
            std::cout << "  Sum of ranks    : " << std::fixed << std::setprecision(8) << rank_sum
                      << "\n";
            std::cout << "  Time (max/rank) : " << std::setprecision(6) << "read " << t_max[0]
                      << " s, build " << t_max[1] << " s, pagerank " << t_max[2] << " s, write "
                      << t_max[3] << " s\n";
            if (!res.converged)
            {
                std::cerr << "Warning: L1 change " << res.diff << " is still above --tol after "
                          << res.iters << " iterations; raise --max-iter or --tol\n";
            }
            if (cfg.dead_ends == DeadEndMode::Remove && n_core < n)
            {
                std::cout << "  Note: restored vertices add rank on top of the core's total of 1,"
                          << " so the sum exceeds 1 (see README)\n";
            }

            if (!top.empty())
            {
                std::cout << "\nTop " << top.size() << " vertices:\n";
                for (size_t i = 0; i < top.size(); ++i)
                {
                    std::cout << "  " << std::setw(2) << (i + 1) << ". vertex " << std::setw(6)
                              << top[i].first << " : " << std::fixed << std::setprecision(8)
                              << top[i].second << "\n";
                }
            }
            if (!cfg.output_path.empty())
            {
                std::cout << "\nWrote ranks to " << cfg.output_path << "\n";
            }
        }

        int exit_code = 0;
        if (cfg.verify)
        {
            // Collect the distributed result on rank 0 (verification only).
            std::vector<double> full(ctx.rank == 0 ? static_cast<size_t>(n) : 0);
            MPI_Gatherv(mpi_buf(rank_local), g.local_n, MPI_DOUBLE, mpi_buf(full), g.counts.data(),
                        g.displs.data(), MPI_DOUBLE, 0, ctx.comm);
            if (ctx.rank == 0)
            {
                // Independent path: serial file read, serial graph build, serial
                // PageRank. Only the line parser is shared with the MPI path.
                std::vector<Edge> all_edges;
                if (!cfg.input_path.empty())
                {
                    all_edges = read_edges_serial(cfg.input_path).edges;
                }
                else
                {
                    generate_edges(n, cfg.avg_degree, cfg.seed, 0, n, all_edges);
                }
                const CSRGraph ref = build_incoming_csr(n, all_edges);
                std::vector<double> seq;
                if (cfg.dead_ends == DeadEndMode::Redistribute)
                {
                    int seq_iters = 0;
                    double seq_diff = 0.0;
                    // Run exactly as many iterations as the MPI run did. With its
                    // own stopping test, rounding could make the two versions stop
                    // one iteration apart and differ by about tol.
                    seq = sequential_pagerank(ref, cfg.damping, 0.0, res.iters, seq_iters, seq_diff);
                }
                else
                {
                    seq = sequential_remove_solve_restore(ref, cfg.damping, res.iters);
                }

                double max_abs_err = 0.0;
                for (int v = 0; v < n; ++v)
                {
                    max_abs_err = std::max(max_abs_err, std::fabs(full[v] - seq[v]));
                }
                constexpr double kVerifyTol = 1e-11;
                const bool pass = max_abs_err < kVerifyTol;
                std::cout << "\nVerification vs sequential:\n";
                std::cout << "  Sequential iters: " << res.iters << " (same count as MPI)\n";
                std::cout << "  Max abs error   : " << std::scientific << std::setprecision(6)
                          << max_abs_err << "\n";
                std::cout << "  Status          : " << (pass ? "PASS" : "FAIL") << "\n";
                if (!pass)
                    exit_code = 1;
            }
        }

        MPI_Bcast(&exit_code, 1, MPI_INT, 0, ctx.comm);
        return exit_code;
    }

} // namespace

// @brief Entry point: initialises MPI, parses arguments on every rank, runs the program.
// @param argc, argv Command line.
// @return 0 on success, 1 on any error (the same on all ranks).
int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    Ctx ctx{MPI_COMM_WORLD, 0, 1};
    MPI_Comm_rank(ctx.comm, &ctx.rank);
    MPI_Comm_size(ctx.comm, &ctx.size);

    Config cfg;
    std::string parse_err;
    if (!parse_args(argc, argv, cfg, parse_err))
    {
        if (ctx.rank == 0)
        {
            std::cerr << "Error: " << parse_err << "\n\n";
            print_usage(argv[0]);
        }
        MPI_Finalize();
        return 1;
    }

    if (cfg.show_help)
    {
        if (ctx.rank == 0)
        {
            print_usage(argv[0]);
        }
        MPI_Finalize();
        return 0;
    }

    int exit_code = 1;
    try
    {
        exit_code = run(ctx, cfg);
    }
    catch (const FatalError &)
    {
        exit_code = 1; // already reported; every rank threw at the same point
    }
    catch (const std::exception &ex)
    {
        // Raised on this rank alone (e.g. std::bad_alloc). The other ranks may
        // be waiting in a collective, so MPI_Abort is the only safe way out.
        std::cerr << "Fatal error on rank " << ctx.rank << ": " << ex.what() << "\n";
        MPI_Abort(ctx.comm, 1);
    }

    MPI_Finalize();
    return exit_code;
}
