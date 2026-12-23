// parallel.c - PageRank with MPI (lectures 26-29).
//
//   new_rank = damping * M * old_rank + (1 - damping) / n
//
// Build:  mpicc -O3 -std=c11 -Wall -Wextra -o parallel src/parallel.c -lm
// Run:    mpirun -np 4 ./parallel --input tests/bus_stops.txt
//
// THE IDEA
// The vertices are divided into equal blocks, one block per process:
//   process 0 owns vertices 0 .. n/P - 1, process 1 the next n/P, and so on.
// Every process computes the new ranks of ITS OWN vertices only. To do that it
// needs the incoming links of its vertices (it keeps only those), and the
// value rank/out_degree of every page that links to them, which can be owned
// by any process. So after every iteration the processes exchange those values.
//
// STEPS (see main at the bottom)
//   1. Every process reads the settings and the input file (or generates the
//      same random graph). No communication is needed: all processes see the
//      same input.
//   2. Every process builds the incoming-link lists of its own vertices.
//      MPI_Allreduce adds up the out-degree counts found by all processes.
//   3. PageRank iterations. In each iteration every process
//        a) computes the new ranks of its own vertices,
//        b) MPI_Allreduce: adds up the total change (to test convergence) and
//           the rank sitting on dead ends (needed by the next iteration),
//        c) MPI_Allgatherv: shares rank/out_degree of its vertices with all.
//   4. MPI_Gatherv collects all ranks on process 0, which prints the results.
//   5. Correctness check: process 0 computes the ranks again the serial way
//      and compares them element by element: RESULT: MATCH or MISMATCH.
//
// Only steps 2-4 are timed (computation + communication). Reading the input
// and writing the output are file I/O and are timed separately.

#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <limits.h>
#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Vertex IDs must stay below this, so that the number of vertices fits in an int.
#define LARGEST_ALLOWED_ID 2147483646LL
// How many malformed lines are listed in the warning.
#define BAD_LINES_TO_SHOW 5
// Largest allowed difference between the parallel and the serial rank of a vertex.
#define CHECK_TOLERANCE 1e-6

// ====================================================================
// Settings (filled in from the command line; the same on every process)
// ====================================================================
char *input_file = NULL;              // --input
char *output_file = NULL;             // --output
int generate_count = 0;               // --generate N: make a random graph with N vertices
int links_per_page = 8;               // --avg-degree: out-links per generated page
unsigned long long random_seed = 42;  // --seed
int declared_vertices = 0;            // --vertices: total vertex count (0 = largest ID + 1)
double damping = 0.85;                // --damping: beta in the formula
double tolerance = 1e-8;              // --tol: stop when the total change is smaller (0 = never stop early)
int max_iterations = 100;             // --max-iter
int top_count = 10;                   // --top: how many top pages to print
int remove_dead_ends = 0;             // --dead-ends remove sets this to 1
int strict_mode = 0;                  // --strict: stop at the first malformed line
int run_check = 1;                    // --no-check sets this to 0
int show_help = 0;                    // --help
char argument_error[256] = "";        // message for an invalid command line

// ====================================================================
// MPI: who am I, and which vertices do I own?
// ====================================================================
int my_rank = 0;              // this process's number: 0, 1, ..., num_processes - 1
int num_processes = 1;        // total number of processes
int *block_first = NULL;      // block_first[p] = first vertex owned by process p
int *block_size = NULL;       // block_size[p]  = number of vertices owned by process p
int my_first_vertex = 0;      // this process owns vertices my_first_vertex ...
int my_last_vertex = 0;       // ... up to my_last_vertex - 1
double communication_time = 0.0; // seconds spent inside MPI calls (timed part only)

// ====================================================================
// The edge list, as read (duplicates included)
// ====================================================================
int *edge_from = NULL;        // edge k goes from page edge_from[k] ...
int *edge_to = NULL;          // ... to page edge_to[k]
long long edge_count = 0;
long long edge_capacity = 0;
long long largest_id = -1;    // largest vertex ID seen in the input

long long malformed_count = 0;
long long bad_line_number[BAD_LINES_TO_SHOW];
int bad_line_too_large[BAD_LINES_TO_SHOW];

// ====================================================================
// The graph: incoming-link lists of the vertices list_first .. list_last-1
// ====================================================================
// The pages linking TO vertex v are
//     incoming_from[incoming_start[v - list_first]] ... incoming_from[incoming_start[v - list_first + 1] - 1]
// Normally a process stores only the lists of its own vertices
// (list_first = my_first_vertex); for the serial check and for
// "--dead-ends remove" it stores all of them (list_first = 0).
int num_vertices = 0;
int list_first = 0;
int list_last = 0;
long long *incoming_start = NULL;
int *incoming_from = NULL;
int *out_degree = NULL;          // out-degree of EVERY vertex (length num_vertices)
long long duplicate_count = 0;   // duplicates found in my own vertices' lists
long long self_loop_count = 0;   // self-loops found in my own vertices' lists

// Results of the parallel power iteration.
int iterations_done = 0;
double final_change = 0.0;
int has_converged = 0;

// ====================================================================
// Small helpers
// ====================================================================

// @brief Allocates memory; if there is none left, stops ALL processes.
// @param bytes Number of bytes needed.
// @return Pointer to the new memory.
// Why MPI_Abort: running out of memory may happen on one process only, and the
// others would otherwise wait for it forever in their next MPI call.
void *allocate(size_t bytes)
{
    void *memory = malloc(bytes > 0 ? bytes : 1);
    if (memory == NULL)
    {
        fprintf(stderr, "Error: out of memory on process %d\n", my_rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return memory;
}

// @brief Allocates memory filled with zeros; if there is none left, stops ALL processes.
// @param bytes Number of bytes needed.
// @return Pointer to the new memory.
void *allocate_zeros(size_t bytes)
{
    void *memory = calloc(bytes > 0 ? bytes : 1, 1);
    if (memory == NULL)
    {
        fprintf(stderr, "Error: out of memory on process %d\n", my_rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return memory;
}

// @brief Changes the size of a memory block; if that fails, stops ALL processes.
// @param memory Block to resize.
// @param bytes  New size in bytes.
// @return Pointer to the resized block.
void *resize(void *memory, size_t bytes)
{
    void *bigger = realloc(memory, bytes);
    if (bigger == NULL)
    {
        fprintf(stderr, "Error: out of memory on process %d\n", my_rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return bigger;
}

// @brief Ends the program with exit code 1 after an error that EVERY process found.
// @return Never returns.
// Every process reads the same input and settings, so they all find the same
// error at the same point, and they can all finish MPI normally.
void stop_program(void)
{
    MPI_Finalize();
    exit(1);
}

// ====================================================================
// Step 1a: command-line settings (same code as serial.c)
// ====================================================================

// @brief Prints the list of options.
// @param program_name Name of the program (argv[0]).
// @return Nothing.
void print_usage(const char *program_name)
{
    printf("Usage: mpirun -np <P> %s [options]\n\n", program_name);
    printf("Options:\n");
    printf("  --input <path>      Directed edge list: 'src dst' per line, '#' comments\n");
    printf("  --generate <N>      Random directed graph with N vertices\n");
    printf("  --avg-degree <K>    Out-links per vertex for --generate (default: 8)\n");
    printf("  --seed <S>          Random seed for --generate (default: 42)\n");
    printf("  --vertices <N>      Vertex count for --input (default: largest ID + 1)\n");
    printf("  --damping <d>       Damping factor beta in (0, 1]; 1 = no taxation (default: 0.85)\n");
    printf("  --tol <eps>         Stop when the total change is below eps; 0 = always run\n");
    printf("                      --max-iter iterations (default: 1e-8)\n");
    printf("  --max-iter <M>      Maximum number of iterations (default: 100)\n");
    printf("  --dead-ends <mode>  redistribute (default) or remove (remove, solve, restore)\n");
    printf("  --strict            Stop at the first malformed input line instead of skipping it\n");
    printf("  --top <K>           Number of top-ranked vertices to print (default: 10)\n");
    printf("  --output <path>     Write '<vertex_id> <rank>' lines sorted by vertex ID\n");
    printf("  --no-check          Skip the built-in comparison with the serial computation\n");
    printf("  --help              Show this help message\n");
}

// @brief Converts text to an int, accepting only a complete whole number.
// @param text   The text, e.g. "42".
// @param result [out] The number.
// @return 1 if the text is a valid int, 0 otherwise.
int text_to_int(const char *text, int *result)
{
    char *end;
    long long value = strtoll(text, &end, 10);
    if (end == text || *end != '\0' || value < INT_MIN || value > INT_MAX)
        return 0;
    *result = (int)value;
    return 1;
}

// @brief Converts text to a finite double, accepting only a complete number.
// @param text   The text, e.g. "0.85".
// @param result [out] The number.
// @return 1 if the text is a valid number, 0 otherwise.
int text_to_double(const char *text, double *result)
{
    char *end;
    double value = strtod(text, &end);
    if (end == text || *end != '\0' || !isfinite(value))
        return 0;
    *result = value;
    return 1;
}

// @brief Converts text to a non-negative 64-bit number (the random seed).
// @param text   The text.
// @param result [out] The number.
// @return 1 if valid, 0 otherwise.
int text_to_seed(const char *text, unsigned long long *result)
{
    // strtoull would silently turn "-1" into a huge number, so reject '-' first.
    if (strchr(text, '-') != NULL)
        return 0;
    char *end;
    unsigned long long value = strtoull(text, &end, 10);
    if (end == text || *end != '\0')
        return 0;
    *result = value;
    return 1;
}

// @brief Reads the command line into the settings variables.
// @param argc Number of arguments.
// @param argv The arguments.
// @return 1 if the command line is valid, 0 if not (argument_error says why).
int read_arguments(int argc, char **argv)
{
    for (int i = 1; i < argc; i++)
    {
        char *name = argv[i];

        // Options without a value.
        if (strcmp(name, "--help") == 0 || strcmp(name, "-h") == 0)
        {
            show_help = 1;
            return 1;
        }
        if (strcmp(name, "--strict") == 0)
        {
            strict_mode = 1;
            continue;
        }
        if (strcmp(name, "--no-check") == 0)
        {
            run_check = 0;
            continue;
        }
        if (strcmp(name, "--verify") == 0)
        {
            run_check = 1; // the check is on by default anyway
            continue;
        }

        // Every other option needs a value after it.
        if (i + 1 >= argc)
        {
            snprintf(argument_error, sizeof argument_error, "Missing value for %s (or unknown argument)", name);
            return 0;
        }
        char *value = argv[i + 1];
        i++;
        int ok = 1;

        if (strcmp(name, "--input") == 0)
            input_file = value;
        else if (strcmp(name, "--output") == 0)
            output_file = value;
        else if (strcmp(name, "--generate") == 0)
            ok = text_to_int(value, &generate_count) && generate_count > 0;
        else if (strcmp(name, "--avg-degree") == 0)
            ok = text_to_int(value, &links_per_page) && links_per_page >= 0;
        else if (strcmp(name, "--seed") == 0)
            ok = text_to_seed(value, &random_seed);
        else if (strcmp(name, "--vertices") == 0)
            ok = text_to_int(value, &declared_vertices) && declared_vertices > 0;
        else if (strcmp(name, "--damping") == 0)
            ok = text_to_double(value, &damping) && damping > 0.0 && damping <= 1.0;
        else if (strcmp(name, "--tol") == 0)
            ok = text_to_double(value, &tolerance) && tolerance >= 0.0;
        else if (strcmp(name, "--max-iter") == 0)
            ok = text_to_int(value, &max_iterations) && max_iterations > 0;
        else if (strcmp(name, "--top") == 0)
            ok = text_to_int(value, &top_count) && top_count >= 0;
        else if (strcmp(name, "--dead-ends") == 0)
        {
            if (strcmp(value, "redistribute") == 0)
                remove_dead_ends = 0;
            else if (strcmp(value, "remove") == 0)
                remove_dead_ends = 1;
            else
                ok = 0;
        }
        else
        {
            snprintf(argument_error, sizeof argument_error, "Unknown argument: %s", name);
            return 0;
        }

        if (!ok)
        {
            snprintf(argument_error, sizeof argument_error, "Invalid value for %s: '%s'", name, value);
            return 0;
        }
    }

    if (input_file == NULL && generate_count == 0)
    {
        snprintf(argument_error, sizeof argument_error, "Specify either --input <path> or --generate <N>");
        return 0;
    }
    if (input_file != NULL && generate_count > 0)
    {
        snprintf(argument_error, sizeof argument_error, "Cannot use both --input and --generate together");
        return 0;
    }
    if (declared_vertices > 0 && generate_count > 0)
    {
        snprintf(argument_error, sizeof argument_error, "--vertices applies only to --input");
        return 0;
    }
    return 1;
}

// ====================================================================
// Step 1b: reading or generating the edges (same code as serial.c)
// ====================================================================

// @brief Adds one edge to the edge list, making the arrays bigger when they are full.
// @param from Source page.
// @param to   Destination page.
// @return Nothing.
void add_edge(int from, int to)
{
    if (edge_count == edge_capacity)
    {
        // Doubling the size keeps the total copying work small.
        edge_capacity = (edge_capacity == 0) ? 1024 : 2 * edge_capacity;
        edge_from = resize(edge_from, (size_t)edge_capacity * sizeof(int));
        edge_to = resize(edge_to, (size_t)edge_capacity * sizeof(int));
    }
    edge_from[edge_count] = from;
    edge_to[edge_count] = to;
    edge_count++;
}

// @brief Frees the edge list (it is not needed once the graph is built).
// @return Nothing.
void free_edges(void)
{
    free(edge_from);
    free(edge_to);
    edge_from = NULL;
    edge_to = NULL;
    edge_count = 0;
    edge_capacity = 0;
}

// @brief Works out what one line of the input file contains.
// @param text The line (it is changed: a '#' comment is cut off).
// @param from [out] Source vertex, when the line is an edge.
// @param to   [out] Destination vertex, when the line is an edge.
// @return 0 = blank or comment line, 1 = valid edge, 2 = malformed, 3 = vertex ID too large.
int parse_line(char *text, long long *from, long long *to)
{
    // Everything after '#' is a comment.
    char *comment = strchr(text, '#');
    if (comment != NULL)
        *comment = '\0';

    // A valid line has only digits and spaces/tabs (and the line ending).
    // So "-1 2", "4 2.5" and "1 abc" are rejected right here.
    int digits_in_a_row = 0;
    int too_large = 0;
    for (char *c = text; *c != '\0'; c++)
    {
        if (isdigit((unsigned char)*c))
        {
            digits_in_a_row++;
            if (digits_in_a_row > 10) // more than 10 digits cannot be a valid ID
                too_large = 1;
        }
        else if (isspace((unsigned char)*c)) // space, tab, '\r' (Windows line ending), '\n'
            digits_in_a_row = 0;
        else
            return 2;
    }

    // Read up to three things: two numbers and anything extra after them.
    char extra;
    int found = sscanf(text, "%lld %lld %c", from, to, &extra);
    if (found == EOF)
        return 0; // nothing on the line
    if (found != 2)
        return 2; // one number ("2") or three ("1 2 3")
    if (too_large || *from > LARGEST_ALLOWED_ID || *to > LARGEST_ALLOWED_ID)
        return 3;
    return 1;
}

// @brief Remembers a malformed line, so the first few can be listed in the warning.
// @param line_number Line number in the file (starting at 1).
// @param too_large   1 if the problem was a too-large vertex ID.
// @return Nothing.
void note_bad_line(long long line_number, int too_large)
{
    if (malformed_count < BAD_LINES_TO_SHOW)
    {
        bad_line_number[malformed_count] = line_number;
        bad_line_too_large[malformed_count] = too_large;
    }
    malformed_count++;
}

// @brief Reads all edges of the input file into the edge list.
// @param file_name Path of the edge-list file.
// @return 1 on success, 0 if the file cannot be opened.
int read_input_file(const char *file_name)
{
    FILE *file = fopen(file_name, "r");
    if (file == NULL)
        return 0;

    char line[1024];
    long long line_number = 0;
    while (fgets(line, sizeof line, file) != NULL)
    {
        line_number++;

        // A line longer than the buffer cannot be a valid edge: skip the rest of it.
        if (strchr(line, '\n') == NULL && !feof(file))
        {
            int c = fgetc(file);
            while (c != '\n' && c != EOF)
                c = fgetc(file);
            note_bad_line(line_number, 0);
            continue;
        }

        // Windows Notepad may put 3 invisible bytes (a "BOM") at the very start of the file.
        char *text = line;
        if (line_number == 1 && (unsigned char)line[0] == 0xEF && (unsigned char)line[1] == 0xBB &&
            (unsigned char)line[2] == 0xBF)
            text = line + 3;

        long long from, to;
        int kind = parse_line(text, &from, &to);
        if (kind == 1)
        {
            add_edge((int)from, (int)to);
            if (from > largest_id)
                largest_id = from;
            if (to > largest_id)
                largest_id = to;
        }
        else if (kind == 2 || kind == 3)
        {
            note_bad_line(line_number, kind == 3);
            if (strict_mode)
                break; // main() reports the error
        }
    }
    fclose(file);
    return 1;
}

// @brief Gives the next number of a simple pseudo-random sequence (a linear congruential generator).
// @param state [in/out] The generator's state; the same seed always gives the same sequence.
// @return A pseudo-random number between 0 and 2^31 - 1.
unsigned long long next_random(unsigned long long *state)
{
    *state = *state * 6364136223846793005ULL + 1442695040888963407ULL;
    return *state >> 33; // the high bits are the most random ones
}

// @brief Generates the same random graph as serial.c: every page links to
//        links_per_page random pages, except every 50th page (a dead end).
//        Only edges INTO vertices keep_first .. keep_last-1 are stored.
// @param n          Number of vertices.
// @param keep_first First destination vertex to keep.
// @param keep_last  One past the last destination vertex to keep.
// @return Nothing.
// Every process walks through the whole random sequence, so all processes
// (and serial.c) see exactly the same graph; each one just keeps its part.
void generate_graph(int n, int keep_first, int keep_last)
{
    unsigned long long state = random_seed;
    for (int page = 0; page < n; page++)
    {
        if (n >= 50 && page % 50 == 49)
            continue; // a dead end: no out-links
        for (int k = 0; k < links_per_page; k++)
        {
            int target = (int)(next_random(&state) % (unsigned long long)n);
            if (target == page && n > 1)
                target = (target + 1) % n; // no self-links in generated graphs
            if (target >= keep_first && target < keep_last)
                add_edge(page, target);
        }
    }
}

// ====================================================================
// Step 2: dividing the vertices and building the incoming-link lists
// ====================================================================

// @brief Divides vertices 0 .. n-1 into num_processes blocks of (almost) equal size.
// @param n Number of vertices.
// @return Nothing (fills block_first, block_size, my_first_vertex, my_last_vertex).
// Block p is vertices p*n/P .. (p+1)*n/P - 1; sizes differ by at most one.
// With more processes than vertices, some blocks are simply empty.
void divide_vertices_into_blocks(int n)
{
    block_first = allocate((size_t)num_processes * sizeof(int));
    block_size = allocate((size_t)num_processes * sizeof(int));
    for (int p = 0; p < num_processes; p++)
    {
        int first = (int)((long long)p * n / num_processes);
        int last = (int)((long long)(p + 1) * n / num_processes);
        block_first[p] = first;
        block_size[p] = last - first;
    }
    my_first_vertex = block_first[my_rank];
    my_last_vertex = block_first[my_rank] + block_size[my_rank];
}

// @brief Compares two ints, for sorting with qsort (smallest first).
// @param a Pointer to the first int.
// @param b Pointer to the second int.
// @return Negative if *a < *b, zero if equal, positive if *a > *b.
int compare_ints(const void *a, const void *b)
{
    int x = *(const int *)a;
    int y = *(const int *)b;
    return (x > y) - (x < y);
}

// @brief Builds the incoming-link lists of vertices first .. last-1 from the
//        edge list, removing duplicate edges, and counts out-degrees.
// @param first First vertex whose list is built.
// @param last  One past the last vertex whose list is built.
// @return Nothing.
// The out-degrees counted here come only from the lists built here. When a
// process builds only its own vertices' lists, it sees only part of each
// page's out-links, so main() adds the counts of all processes together.
void build_graph(int first, int last)
{
    int count = last - first;
    list_first = first;
    list_last = last;

    // 1. Count the incoming edges of every vertex in the range.
    incoming_start = allocate_zeros(((size_t)count + 1) * sizeof(long long));
    for (long long k = 0; k < edge_count; k++)
    {
        int to = edge_to[k];
        if (to >= first && to < last)
            incoming_start[to - first + 1]++;
    }

    // 2. Running total: vertex v's list starts where vertex v-1's list ends.
    for (int i = 0; i < count; i++)
        incoming_start[i + 1] += incoming_start[i];

    // 3. Put every edge's source into its destination's list.
    long long *next_free = allocate((size_t)count * sizeof(long long));
    for (int i = 0; i < count; i++)
        next_free[i] = incoming_start[i];
    incoming_from = allocate((size_t)incoming_start[count] * sizeof(int));
    for (long long k = 0; k < edge_count; k++)
    {
        int to = edge_to[k];
        if (to >= first && to < last)
        {
            incoming_from[next_free[to - first]] = edge_from[k];
            next_free[to - first]++;
        }
    }
    free(next_free);

    // 4. Sort every list, so equal sources sit next to each other, and keep
    //    each source once. Lists are moved left to close the gaps.
    long long write_position = 0;
    duplicate_count = 0;
    self_loop_count = 0;
    for (int i = 0; i < count; i++)
    {
        int v = first + i;
        int is_mine = (v >= my_first_vertex && v < my_last_vertex); // count statistics only once
        long long start = incoming_start[i];
        long long end = incoming_start[i + 1];
        qsort(incoming_from + start, (size_t)(end - start), sizeof(int), compare_ints);

        incoming_start[i] = write_position;
        for (long long k = start; k < end; k++)
        {
            int is_first_in_list = (write_position == incoming_start[i]);
            if (is_first_in_list || incoming_from[k] != incoming_from[write_position - 1])
            {
                incoming_from[write_position] = incoming_from[k];
                write_position++;
                if (incoming_from[k] == v && is_mine)
                    self_loop_count++;
            }
            else if (is_mine)
            {
                duplicate_count++;
            }
        }
    }
    incoming_start[count] = write_position;

    // 5. Out-degree: every incoming link of v is an out-link of its source.
    out_degree = allocate_zeros((size_t)num_vertices * sizeof(int));
    for (long long k = 0; k < write_position; k++)
        out_degree[incoming_from[k]]++;
}

// @brief Frees the incoming-link lists and the out-degrees.
// @return Nothing.
void free_graph(void)
{
    free(incoming_start);
    free(incoming_from);
    free(out_degree);
    incoming_start = NULL;
    incoming_from = NULL;
    out_degree = NULL;
}

// ====================================================================
// Step 3: the parallel PageRank iteration
// ====================================================================

// @brief PageRank power iteration in which every process updates only its own vertices.
// @param my_ranks     [out] Ranks of my vertices (my_ranks[0] is vertex my_first_vertex).
// @param is_active    1 for vertices taking part, 0 for removed ones (all vertices).
// @param degree       Out-degree used to split each vertex's rank (all vertices).
// @param active_count Number of active vertices (the "n" of the formula).
// @return Nothing (sets iterations_done, final_change, has_converged).
//
// For each of my active vertices v:
//   new_rank[v] = (1 - damping) / n  +  damping * dead_end_rank / n
//               + damping * sum over p -> v of share[p],   share[p] = rank[p] / degree[p]
// share[] is needed for ALL vertices (any page may link to mine), so after each
// iteration every process sends the shares of its own vertices to everyone.
void parallel_power_iteration(double *my_ranks, const char *is_active, const int *degree, long long active_count)
{
    int my_count = my_last_vertex - my_first_vertex;
    double one_over_n = 1.0 / (double)active_count;
    double *my_shares = allocate_zeros((size_t)my_count * sizeof(double));        // shares of my vertices
    double *all_shares = allocate_zeros((size_t)num_vertices * sizeof(double));   // shares of all vertices
    double start;

    // Starting ranks: 1/n for every active vertex.
    double my_dead_end_rank = 0.0;
    for (int i = 0; i < my_count; i++)
    {
        int v = my_first_vertex + i;
        my_ranks[i] = is_active[v] ? one_over_n : 0.0;
        if (!is_active[v])
            continue;
        if (degree[v] > 0)
            my_shares[i] = my_ranks[i] / degree[v];
        else
            my_dead_end_rank += my_ranks[i];
    }

    // Total dead-end rank of all processes, and everybody's shares.
    double dead_end_rank;
    start = MPI_Wtime();
    MPI_Allreduce(&my_dead_end_rank, &dead_end_rank, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allgatherv(my_shares, my_count, MPI_DOUBLE, all_shares, block_size, block_first, MPI_DOUBLE,
                   MPI_COMM_WORLD);
    communication_time += MPI_Wtime() - start;

    has_converged = 0;
    iterations_done = 0;
    for (int iteration = 0; iteration < max_iterations; iteration++)
    {
        // a) Compute: new ranks of my own vertices (no communication).
        double base = (1.0 - damping) * one_over_n + damping * dead_end_rank * one_over_n;
        double my_change = 0.0;
        my_dead_end_rank = 0.0;
        for (int i = 0; i < my_count; i++)
        {
            int v = my_first_vertex + i;
            if (!is_active[v])
                continue;
            long long list_begin = incoming_start[v - list_first];
            long long list_end = incoming_start[v - list_first + 1];
            double incoming_sum = 0.0;
            for (long long k = list_begin; k < list_end; k++)
                incoming_sum += all_shares[incoming_from[k]];
            double new_rank = base + damping * incoming_sum;
            my_change += fabs(new_rank - my_ranks[i]);
            my_ranks[i] = new_rank;
            if (degree[v] > 0)
                my_shares[i] = new_rank / degree[v];
            else
                my_dead_end_rank += new_rank;
        }

        // b) Add up two numbers over all processes in ONE call:
        //    [0] the total change (for the convergence test),
        //    [1] the total rank on dead ends (for the next iteration's base).
        double my_numbers[2] = {my_change, my_dead_end_rank};
        double total_numbers[2];
        start = MPI_Wtime();
        MPI_Allreduce(my_numbers, total_numbers, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        communication_time += MPI_Wtime() - start;

        iterations_done = iteration + 1;
        final_change = total_numbers[0];
        dead_end_rank = total_numbers[1];
        if (final_change < tolerance)
        {
            has_converged = 1;
            break; // every process gets the same total, so all stop together
        }

        // c) Share: everybody gets the new shares of all vertices.
        //    Not needed after the last iteration.
        if (iteration + 1 < max_iterations)
        {
            start = MPI_Wtime();
            MPI_Allgatherv(my_shares, my_count, MPI_DOUBLE, all_shares, block_size, block_first, MPI_DOUBLE,
                           MPI_COMM_WORLD);
            communication_time += MPI_Wtime() - start;
        }
    }
    free(my_shares);
    free(all_shares);
}

// ====================================================================
// Serial helpers on the WHOLE graph (list_first must be 0). Used for
// "--dead-ends remove" and for the correctness check. Same as serial.c.
// ====================================================================

// @brief The "remove" step: removes dead ends again and again, because removing a
//        dead end can turn the pages that linked to it into new dead ends.
// @param is_active      [out] 1 for vertices left in the core, 0 for removed ones.
// @param core_degree    [out] Out-degree counting only links to core vertices.
// @param removal_order  [out] Removed vertices, in the order they were removed.
// @return Number of removed vertices.
// Every process does this itself on the whole graph, so all get the same core.
int remove_dead_end_vertices(char *is_active, int *core_degree, int *removal_order)
{
    int n = num_vertices;
    int removed = 0;

    // The first dead ends: pages with no out-links at all.
    for (int v = 0; v < n; v++)
    {
        core_degree[v] = out_degree[v];
        is_active[v] = (out_degree[v] > 0);
        if (!is_active[v])
        {
            removal_order[removed] = v;
            removed++;
        }
    }

    // removal_order also works as a queue: take each removed page in turn and
    // take one out-link away from every page that links to it.
    for (int next = 0; next < removed; next++)
    {
        int x = removal_order[next];
        for (long long k = incoming_start[x]; k < incoming_start[x + 1]; k++)
        {
            int p = incoming_from[k];
            if (is_active[p])
            {
                core_degree[p]--;
                if (core_degree[p] == 0) // p just became a dead end
                {
                    is_active[p] = 0;
                    removal_order[removed] = p;
                    removed++;
                }
            }
        }
    }
    return removed;
}

// @brief The "restore" step: gives every removed vertex the rank its in-links send it,
//        rank[x] = sum over p -> x of rank[p] / out_degree[p] (original out-degree).
// @param rank          [in/out] Ranks of all vertices; removed vertices are filled in.
// @param removal_order Removed vertices in removal order.
// @param removed       Number of removed vertices.
// @return Nothing.
// Restoring in REVERSE removal order works because the pages linking to x were
// removed after x (or are in the core), so their ranks are already known.
void restore_removed_vertices(double *rank, const int *removal_order, int removed)
{
    for (int i = removed - 1; i >= 0; i--)
    {
        int x = removal_order[i];
        double incoming_sum = 0.0;
        for (long long k = incoming_start[x]; k < incoming_start[x + 1]; k++)
        {
            int p = incoming_from[k];
            incoming_sum += rank[p] / out_degree[p];
        }
        rank[x] = incoming_sum;
    }
}

// @brief Serial PageRank power iteration on the whole graph (same as serial.c), for the check.
// @param rank         [out] Rank of every vertex.
// @param is_active    1 for vertices taking part, 0 for removed ones.
// @param degree       Out-degree used to split each vertex's rank.
// @param active_count Number of active vertices.
// @return Number of iterations done.
int serial_power_iteration(double *rank, const char *is_active, const int *degree, long long active_count)
{
    int n = num_vertices;
    double one_over_n = 1.0 / (double)active_count;
    double *share = allocate_zeros((size_t)n * sizeof(double));
    int iterations = 0;

    for (int v = 0; v < n; v++)
        rank[v] = is_active[v] ? one_over_n : 0.0;

    for (int iteration = 0; iteration < max_iterations; iteration++)
    {
        double dead_end_rank = 0.0;
        for (int v = 0; v < n; v++)
        {
            if (!is_active[v])
                continue;
            if (degree[v] > 0)
                share[v] = rank[v] / degree[v];
            else
                dead_end_rank += rank[v];
        }
        double base = (1.0 - damping) * one_over_n + damping * dead_end_rank * one_over_n;
        double total_change = 0.0;
        for (int v = 0; v < n; v++)
        {
            if (!is_active[v])
                continue;
            double incoming_sum = 0.0;
            for (long long k = incoming_start[v]; k < incoming_start[v + 1]; k++)
                incoming_sum += share[incoming_from[k]];
            double new_rank = base + damping * incoming_sum;
            total_change += fabs(new_rank - rank[v]);
            rank[v] = new_rank;
        }
        iterations = iteration + 1;
        if (total_change < tolerance)
            break;
    }
    free(share);
    return iterations;
}

// ====================================================================
// Step 5: correctness check (process 0 only, after everything else)
// ====================================================================

// @brief Computes the ranks again the serial way and compares them with the parallel ranks.
// @param parallel_ranks Ranks of all vertices from the parallel run.
// @return 1 if every vertex differs by at most CHECK_TOLERANCE (MATCH), 0 otherwise.
int check_against_serial(const double *parallel_ranks)
{
    int n = num_vertices;
    printf("\nCorrectness check vs serial (same input and options, computed again on process 0):\n");

    // Rebuild the WHOLE graph from scratch, exactly like serial.c does.
    free_graph();
    free_edges();
    malformed_count = 0;
    if (input_file != NULL)
        read_input_file(input_file);
    else
        generate_graph(n, 0, n);
    build_graph(0, n);
    free_edges();

    double *serial_ranks = allocate((size_t)n * sizeof(double));
    char *is_active = allocate_zeros((size_t)n);
    int serial_iterations;
    if (!remove_dead_ends)
    {
        for (int v = 0; v < n; v++)
            is_active[v] = 1;
        serial_iterations = serial_power_iteration(serial_ranks, is_active, out_degree, n);
    }
    else
    {
        int *core_degree = allocate((size_t)n * sizeof(int));
        int *removal_order = allocate((size_t)n * sizeof(int));
        int removed = remove_dead_end_vertices(is_active, core_degree, removal_order);
        serial_iterations = serial_power_iteration(serial_ranks, is_active, core_degree, n - removed);
        restore_removed_vertices(serial_ranks, removal_order, removed);
        free(core_degree);
        free(removal_order);
    }

    // Element-by-element comparison.
    double largest_difference = 0.0;
    int worst_vertex = 0;
    for (int v = 0; v < n; v++)
    {
        double difference = fabs(parallel_ranks[v] - serial_ranks[v]);
        if (difference > largest_difference)
        {
            largest_difference = difference;
            worst_vertex = v;
        }
    }
    int match = (largest_difference <= CHECK_TOLERANCE);
    printf("  Serial iterations : %d (parallel: %d)\n", serial_iterations, iterations_done);
    printf("  Max |parallel - serial| = %.3e at vertex %d (tolerance %.0e, %d vertices compared)\n",
           largest_difference, worst_vertex, CHECK_TOLERANCE, n);
    printf("RESULT: %s\n", match ? "MATCH" : "MISMATCH");

    free(serial_ranks);
    free(is_active);
    return match;
}

// ====================================================================
// Output helpers (process 0)
// ====================================================================

// @brief Counts on how many different machines the processes run.
// @param machine_list [out] Text such as "nodeA x4, nodeB x4" (valid on process 0).
// @param list_size    Size of machine_list.
// @return Number of different machines (valid on process 0).
// Every process sends its machine name to process 0 (MPI_Gather), which counts
// the different names. This fills the "machines" column of results.csv.
int count_machines(char *machine_list, size_t list_size)
{
    char my_name[MPI_MAX_PROCESSOR_NAME];
    int name_length;
    memset(my_name, 0, sizeof my_name);
    MPI_Get_processor_name(my_name, &name_length);

    char *all_names = NULL;
    if (my_rank == 0)
        all_names = allocate((size_t)num_processes * MPI_MAX_PROCESSOR_NAME);
    MPI_Gather(my_name, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, all_names, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0,
               MPI_COMM_WORLD);

    int machines = 0;
    if (my_rank == 0)
    {
        machine_list[0] = '\0';
        for (int p = 0; p < num_processes; p++)
        {
            char *name = all_names + (size_t)p * MPI_MAX_PROCESSOR_NAME;
            // Skip names already counted for an earlier process.
            int seen_before = 0;
            for (int q = 0; q < p; q++)
                if (strcmp(name, all_names + (size_t)q * MPI_MAX_PROCESSOR_NAME) == 0)
                    seen_before = 1;
            if (seen_before)
                continue;
            int processes_here = 0;
            for (int q = p; q < num_processes; q++)
                if (strcmp(name, all_names + (size_t)q * MPI_MAX_PROCESSOR_NAME) == 0)
                    processes_here++;
            machines++;
            size_t used = strlen(machine_list);
            snprintf(machine_list + used, list_size - used, "%s%s x%d", machines > 1 ? ", " : "", name,
                     processes_here);
        }
        free(all_names);
    }
    return machines;
}

// @brief Prints the top_count highest-ranked vertices (ties: lower ID first).
// @param rank Ranks of all vertices.
// @return Nothing.
void print_top_vertices(const double *rank)
{
    int n = num_vertices;
    int show = (top_count < n) ? top_count : n;
    if (show == 0)
        return;
    char *already_shown = allocate_zeros((size_t)n);
    printf("\nTop %d vertices:\n", show);
    for (int place = 1; place <= show; place++)
    {
        int best = -1;
        for (int v = 0; v < n; v++)
            if (!already_shown[v] && (best == -1 || rank[v] > rank[best]))
                best = v;
        already_shown[best] = 1;
        printf("  %2d. vertex %6d : %.8f\n", place, best, rank[best]);
    }
    free(already_shown);
}

// @brief Prints the malformed-line warning (or the error in --strict mode).
// @return Nothing.
void report_malformed_lines(void)
{
    if (malformed_count == 0)
        return;
    if (strict_mode)
    {
        fprintf(stderr, "Error: malformed input at line %lld (%s); rerun without --strict to skip malformed lines\n",
                bad_line_number[0],
                bad_line_too_large[0] ? "vertex ID too large" : "expected two non-negative integers 'src dst'");
        return;
    }
    fprintf(stderr, "Warning: skipped %lld malformed line(s):\n", malformed_count);
    for (int i = 0; i < malformed_count && i < BAD_LINES_TO_SHOW; i++)
        fprintf(stderr, "  line %lld: %s\n", bad_line_number[i],
                bad_line_too_large[i] ? "vertex ID too large" : "expected two non-negative integers 'src dst'");
}

// @brief Writes "<vertex_id> <rank>" lines, one per vertex, sorted by ID.
// @param file_name Output file.
// @param rank      Ranks of all vertices.
// @return 1 on success, 0 on failure.
int write_ranks(const char *file_name, const double *rank)
{
    FILE *file = fopen(file_name, "w");
    if (file == NULL)
        return 0;
    for (int v = 0; v < num_vertices; v++)
        fprintf(file, "%d %.15g\n", v, rank[v]);
    return fclose(file) == 0;
}

// ====================================================================
// main
// ====================================================================

// @brief Runs the parallel PageRank program on every process.
// @param argc Number of arguments.
// @param argv The arguments.
// @return 0 on success, 1 on any error or a failed correctness check.
int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &num_processes);

    // ---- 1a. settings (every process reads the same command line)
    if (!read_arguments(argc, argv))
    {
        if (my_rank == 0)
        {
            fprintf(stderr, "Error: %s\n\n", argument_error);
            print_usage(argv[0]);
        }
        stop_program();
    }
    if (show_help)
    {
        if (my_rank == 0)
            print_usage(argv[0]);
        MPI_Finalize();
        return 0;
    }

    // ---- 1b. input: every process reads the same file (file I/O, timed separately)
    MPI_Barrier(MPI_COMM_WORLD);
    double start_time = MPI_Wtime();
    int n;
    if (input_file != NULL)
    {
        if (!read_input_file(input_file))
        {
            if (my_rank == 0)
                fprintf(stderr, "Error: Failed to open input file: %s\n", input_file);
            stop_program();
        }
        if (my_rank == 0)
            report_malformed_lines();
        if (strict_mode && malformed_count > 0)
            stop_program();
        if (declared_vertices > 0 && largest_id >= declared_vertices)
        {
            if (my_rank == 0)
                fprintf(stderr, "Error: input contains vertex ID %lld but --vertices is %d\n", largest_id,
                        declared_vertices);
            stop_program();
        }
        n = (declared_vertices > 0) ? declared_vertices : (int)(largest_id + 1);
    }
    else
    {
        n = generate_count;
    }
    if (n == 0)
    {
        if (my_rank == 0)
            fprintf(stderr, "Error: graph is empty: the input has no valid edges "
                            "(use --vertices N to declare a graph of isolated vertices)\n");
        stop_program();
    }
    num_vertices = n;
    divide_vertices_into_blocks(n);
    if (generate_count > 0)
    {
        // Keep only the edges into my vertices (remove mode needs the whole graph).
        if (remove_dead_ends)
            generate_graph(n, 0, n);
        else
            generate_graph(n, my_first_vertex, my_last_vertex);
    }
    double my_input_time = MPI_Wtime() - start_time;

    // ---- 2 + 3 + 4. timed part: build graph, iterate, collect the result
    // The barrier makes all processes start the clock at the same moment.
    MPI_Barrier(MPI_COMM_WORLD);
    communication_time = 0.0;
    start_time = MPI_Wtime();
    double moment;

    int my_count = my_last_vertex - my_first_vertex;
    char *is_active = allocate((size_t)n);
    int *core_degree = NULL;
    int *removal_order = NULL;
    int removed = 0;
    const int *degree_used;
    long long active_count;

    if (!remove_dead_ends)
    {
        // Lists of my own vertices only; out-degrees are added up over all processes,
        // because the out-links of one page end up in the lists of many processes.
        build_graph(my_first_vertex, my_last_vertex);
        int *total_out_degree = allocate((size_t)n * sizeof(int));
        moment = MPI_Wtime();
        MPI_Allreduce(out_degree, total_out_degree, n, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        communication_time += MPI_Wtime() - moment;
        free(out_degree);
        out_degree = total_out_degree;

        for (int v = 0; v < n; v++)
            is_active[v] = 1;
        degree_used = out_degree;
        active_count = n;
    }
    else
    {
        // Remove mode: every process builds the whole graph and removes the
        // dead ends itself (no communication), then the core is solved in parallel.
        build_graph(0, n);
        core_degree = allocate((size_t)n * sizeof(int));
        removal_order = allocate((size_t)n * sizeof(int));
        removed = remove_dead_end_vertices(is_active, core_degree, removal_order);
        if (removed == n)
        {
            if (my_rank == 0)
                fprintf(stderr, "Error: --dead-ends remove: removing dead ends removed every vertex (the graph "
                                "has no cycle), so no core is left to solve; use --dead-ends redistribute\n");
            stop_program();
        }
        degree_used = core_degree;
        active_count = n - removed;
    }
    free_edges();
    double build_done = MPI_Wtime();

    double *my_ranks = allocate((size_t)my_count * sizeof(double));
    parallel_power_iteration(my_ranks, is_active, degree_used, active_count);

    // Collect everybody's ranks on process 0 (block p goes to position block_first[p]).
    double *all_ranks = NULL;
    if (my_rank == 0)
        all_ranks = allocate((size_t)n * sizeof(double));
    moment = MPI_Wtime();
    MPI_Gatherv(my_ranks, my_count, MPI_DOUBLE, all_ranks, block_size, block_first, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    communication_time += MPI_Wtime() - moment;
    if (remove_dead_ends && my_rank == 0)
        restore_removed_vertices(all_ranks, removal_order, removed);
    double end_time = MPI_Wtime();

    // ---- timing summary: the slowest process decides the parallel time
    double my_total = end_time - start_time;
    double my_times[4] = {my_total, build_done - start_time, end_time - build_done, my_input_time};
    double slowest[4];
    MPI_Reduce(my_times, slowest, 4, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    // Load balance: computation = total minus time inside MPI calls. Waiting for a
    // slower process happens inside MPI calls, so imbalance shows up as communication.
    double my_load[2] = {my_total - communication_time, communication_time};
    double load_min[2], load_max[2], load_sum[2];
    MPI_Reduce(my_load, load_min, 2, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(my_load, load_max, 2, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(my_load, load_sum, 2, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    // ---- graph statistics: every process counts its own vertices, process 0 adds them up
    long long my_links = 0, my_dead_ends = 0, my_no_in = 0, my_isolated = 0;
    for (int v = my_first_vertex; v < my_last_vertex; v++)
    {
        long long in_links = incoming_start[v - list_first + 1] - incoming_start[v - list_first];
        my_links += in_links;
        my_dead_ends += (out_degree[v] == 0);
        my_no_in += (in_links == 0);
        my_isolated += (in_links == 0 && out_degree[v] == 0);
    }
    long long my_counts[6] = {my_links, duplicate_count, self_loop_count, my_dead_ends, my_no_in, my_isolated};
    long long total_counts[6];
    MPI_Reduce(my_counts, total_counts, 6, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    long long fewest_links, most_links;
    MPI_Reduce(&my_links, &fewest_links, 1, MPI_LONG_LONG, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&my_links, &most_links, 1, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    char machine_list[1024];
    int machines = count_machines(machine_list, sizeof machine_list);

    // ---- output: process 0 has all ranks
    int exit_code = 0;
    if (my_rank == 0)
    {
        double write_time = 0.0;
        if (output_file != NULL)
        {
            double write_start = MPI_Wtime();
            if (!write_ranks(output_file, all_ranks))
            {
                fprintf(stderr, "Error: Failed to write output file: %s\n", output_file);
                exit_code = 1;
            }
            write_time = MPI_Wtime() - write_start;
        }

        double rank_sum = 0.0;
        for (int v = 0; v < n; v++)
            rank_sum += all_ranks[v];

        printf("PageRank (MPI)\n");
        printf("  Vertices        : %d\n", n);
        printf("  Edges           : %lld (%lld duplicates removed)\n", total_counts[0], total_counts[1]);
        printf("  Self-loops      : %lld\n", total_counts[2]);
        printf("  Dangling nodes  : %lld\n", total_counts[3]);
        printf("  No in-links     : %lld (isolated: %lld)\n", total_counts[4], total_counts[5]);
        if (input_file != NULL)
            printf("  Malformed lines : %lld skipped\n", malformed_count);
        printf("  MPI processes   : %d on %d machine(s): %s\n", num_processes, machines, machine_list);
        printf("  Edges per rank  : min %lld, max %lld\n", fewest_links, most_links);
        if (!remove_dead_ends)
            printf("  Dead ends       : redistributed over all vertices\n");
        else
            printf("  Dead ends       : removed %d vertices, core %d, then restored\n", removed, n - removed);
        printf("  Damping         : %.4f\n", damping);
        printf("  Iterations      : %d / %d%s\n", iterations_done, max_iterations,
               has_converged ? " (converged)" : (tolerance == 0.0 ? " (fixed count)" : " (NOT converged)"));
        printf("  Final L1 diff   : %e\n", final_change);
        printf("  Sum of ranks    : %.8f\n", rank_sum);
        printf("  Time (slowest)  : %.6f s compute+communication (build %.6f s, iterate %.6f s)\n", slowest[0],
               slowest[1], slowest[2]);
        printf("  File I/O        : read %.6f s, write %.6f s (not included above)\n", slowest[3], write_time);
        printf("  Load balance    : compute min %.6f / max %.6f s, communication min %.6f / max %.6f s\n",
               load_min[0], load_max[0], load_min[1], load_max[1]);
        if (remove_dead_ends)
            printf("  Note: restored vertices add rank on top of the core's total of 1, so the sum exceeds 1.\n");
        print_top_vertices(all_ranks);
        if (output_file != NULL && exit_code == 0)
            printf("\nWrote ranks to %s\n", output_file);

        if (run_check && !check_against_serial(all_ranks))
            exit_code = 1;

        // Machine-readable lines for run.sh (times are the slowest process's).
        printf("TIMING parallel total=%.6f build=%.6f iterate=%.6f io_read=%.6f io_write=%.6f "
               "procs=%d machines=%d iters=%d n=%d edges=%lld\n",
               slowest[0], slowest[1], slowest[2], slowest[3], write_time, num_processes, machines,
               iterations_done, n, total_counts[0]);
        printf("LOAD compute_min=%.6f compute_max=%.6f compute_avg=%.6f comm_min=%.6f comm_max=%.6f "
               "comm_avg=%.6f edges_min=%lld edges_max=%lld\n",
               load_min[0], load_max[0], load_sum[0] / num_processes, load_min[1], load_max[1],
               load_sum[1] / num_processes, fewest_links, most_links);
        free(all_ranks);
    }

    free(my_ranks);
    free(is_active);
    free(core_degree);
    free(removal_order);
    free_graph();
    free(block_first);
    free(block_size);
    MPI_Finalize();
    return exit_code;
}
