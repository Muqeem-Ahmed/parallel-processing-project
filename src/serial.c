// serial.c - Serial PageRank (lectures 26-29). This is the "ground truth":
// the MPI version (parallel.c) must give the same ranks.
//
//   new_rank = damping * M * old_rank + (1 - damping) / n
//
// Build:  gcc -O3 -std=c11 -Wall -Wextra -o serial src/serial.c -lm
// Run:    ./serial --input tests/bus_stops.txt
//
// How the program works, step by step (see main at the bottom):
//   1. Read the command-line settings.
//   2. Read the edge list from a file (or generate a random graph).
//   3. Build, for every page, the list of pages that link TO it.
//   4. Run the PageRank power iteration until the ranks stop changing.
//   5. Print statistics and the top pages, and optionally write all ranks.
//
// Dead ends (pages with no out-links) are handled in one of two ways:
//   redistribute (default): the rank sitting on dead ends is shared equally
//                           by all pages in every iteration, so the ranks
//                           always add up to 1.
//   remove:                 the lecture's "remove dead ends, solve, restore".

#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// Vertex IDs must stay below this, so that the number of vertices fits in an int.
#define LARGEST_ALLOWED_ID 2147483646LL
// How many malformed lines are listed in the warning.
#define BAD_LINES_TO_SHOW 5

// ====================================================================
// Settings (filled in from the command line)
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
int show_help = 0;                    // --help
char argument_error[256] = "";        // message for an invalid command line

// ====================================================================
// The edge list, exactly as read (duplicates included)
// ====================================================================
int *edge_from = NULL;        // edge k goes from page edge_from[k] ...
int *edge_to = NULL;          // ... to page edge_to[k]
long long edge_count = 0;     // number of edges stored
long long edge_capacity = 0;  // room in the two arrays
long long largest_id = -1;    // largest vertex ID seen in the input

long long malformed_count = 0;                   // malformed lines skipped
long long bad_line_number[BAD_LINES_TO_SHOW];    // the first few malformed lines ...
int bad_line_too_large[BAD_LINES_TO_SHOW];       // ... and whether the ID was too large

// ====================================================================
// The graph, stored as "incoming links" lists
// ====================================================================
// The pages linking TO page v are
//     incoming_from[incoming_start[v]], ..., incoming_from[incoming_start[v+1] - 1]
// This layout lets every page add up the rank coming in from its in-links,
// which is the "sum over pages p that link to v" of the formula.
int num_vertices = 0;
long long *incoming_start = NULL;
int *incoming_from = NULL;
int *out_degree = NULL;       // number of (distinct) out-links of every page
long long link_count = 0;     // links after removing duplicates
long long duplicate_count = 0;
long long self_loop_count = 0;

// Results of the power iteration.
int iterations_done = 0;
double final_change = 0.0;
int has_converged = 0;

// ====================================================================
// Small helpers
// ====================================================================

// @brief Allocates memory and stops the program if there is none left.
// @param bytes Number of bytes needed.
// @return Pointer to the new memory.
void *allocate(size_t bytes)
{
    void *memory = malloc(bytes > 0 ? bytes : 1);
    if (memory == NULL)
    {
        fprintf(stderr, "Error: out of memory\n");
        exit(1);
    }
    return memory;
}

// @brief Allocates memory filled with zeros and stops the program if there is none left.
// @param bytes Number of bytes needed.
// @return Pointer to the new memory.
void *allocate_zeros(size_t bytes)
{
    void *memory = calloc(bytes > 0 ? bytes : 1, 1);
    if (memory == NULL)
    {
        fprintf(stderr, "Error: out of memory\n");
        exit(1);
    }
    return memory;
}

// @brief Changes the size of a memory block and stops the program if that fails.
// @param memory Block to resize.
// @param bytes  New size in bytes.
// @return Pointer to the resized block.
void *resize(void *memory, size_t bytes)
{
    void *bigger = realloc(memory, bytes);
    if (bigger == NULL)
    {
        fprintf(stderr, "Error: out of memory\n");
        exit(1);
    }
    return bigger;
}

// @brief Current time in seconds, for measuring how long each step takes.
// @return Seconds since a fixed starting point.
double current_time(void)
{
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (double)now.tv_sec + (double)now.tv_nsec / 1e9;
}

// ====================================================================
// Step 1: command-line settings
// ====================================================================

// @brief Prints the list of options.
// @param program_name Name of the program (argv[0]).
// @return Nothing.
void print_usage(const char *program_name)
{
    printf("Usage: %s [options]\n\n", program_name);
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
    printf("  --no-check          parallel only: skip the built-in comparison with serial\n");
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
        if (strcmp(name, "--no-check") == 0 || strcmp(name, "--verify") == 0)
            continue; // only used by parallel.c; accepted here so both take the same options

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
// Step 2: reading or generating the edges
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

// @brief Generates a random directed graph: every page links to links_per_page random pages,
//        except every 50th page, which is a dead end (so dead ends are tested too).
// @param n Number of vertices.
// @return Nothing.
void generate_graph(int n)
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
            add_edge(page, target);
        }
    }
}

// ====================================================================
// Step 3: building the incoming-links lists
// ====================================================================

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

// @brief Builds incoming_start, incoming_from and out_degree from the edge list,
//        and removes duplicate edges.
// @return Nothing.
void build_graph(void)
{
    int n = num_vertices;

    // 1. Count the incoming edges of every page.
    incoming_start = allocate_zeros(((size_t)n + 1) * sizeof(long long));
    for (long long k = 0; k < edge_count; k++)
        incoming_start[edge_to[k] + 1]++;

    // 2. Running total: page v's list starts where page v-1's list ends.
    for (int v = 0; v < n; v++)
        incoming_start[v + 1] += incoming_start[v];

    // 3. Put every edge's source into its destination's list.
    long long *next_free = allocate((size_t)n * sizeof(long long));
    for (int v = 0; v < n; v++)
        next_free[v] = incoming_start[v];
    incoming_from = allocate((size_t)edge_count * sizeof(int));
    for (long long k = 0; k < edge_count; k++)
    {
        int to = edge_to[k];
        incoming_from[next_free[to]] = edge_from[k];
        next_free[to]++;
    }
    free(next_free);

    // 4. Sort every list, so equal sources sit next to each other, and keep
    //    each source once. Lists are moved left to close the gaps.
    long long write_position = 0;
    duplicate_count = 0;
    self_loop_count = 0;
    for (int v = 0; v < n; v++)
    {
        long long start = incoming_start[v];
        long long end = incoming_start[v + 1];
        qsort(incoming_from + start, (size_t)(end - start), sizeof(int), compare_ints);

        incoming_start[v] = write_position;
        for (long long k = start; k < end; k++)
        {
            int is_first_in_list = (write_position == incoming_start[v]);
            if (is_first_in_list || incoming_from[k] != incoming_from[write_position - 1])
            {
                incoming_from[write_position] = incoming_from[k];
                write_position++;
                if (incoming_from[k] == v)
                    self_loop_count++;
            }
            else
            {
                duplicate_count++;
            }
        }
    }
    incoming_start[n] = write_position;
    link_count = write_position;

    // 5. Out-degree: every incoming link of v is an out-link of its source.
    out_degree = allocate_zeros((size_t)n * sizeof(int));
    for (long long k = 0; k < link_count; k++)
        out_degree[incoming_from[k]]++;
}

// ====================================================================
// Step 4: PageRank
// ====================================================================

// @brief The PageRank power iteration (lecture 26) over the active vertices.
// @param rank         [out] Rank of every vertex (inactive vertices get 0).
// @param is_active    1 for vertices taking part, 0 for removed ones.
// @param degree       Out-degree used to split each vertex's rank among its links.
// @param active_count Number of active vertices (the "n" of the formula).
// @return Nothing (sets iterations_done, final_change, has_converged).
//
// Every iteration computes, for each active vertex v:
//   new_rank[v] = (1 - damping) / n                        (taxation / teleport)
//               + damping * dead_end_rank / n              (dead ends shared by all)
//               + damping * sum over p -> v of rank[p] / degree[p]
void power_iteration(double *rank, const char *is_active, const int *degree, long long active_count)
{
    int n = num_vertices;
    double one_over_n = 1.0 / (double)active_count;

    // share[p] = rank[p] / degree[p]: what page p gives to each page it links to.
    // Computing it once per page keeps the division out of the inner loop.
    double *share = allocate_zeros((size_t)n * sizeof(double));

    for (int v = 0; v < n; v++)
        rank[v] = is_active[v] ? one_over_n : 0.0;

    has_converged = 0;
    iterations_done = 0;
    for (int iteration = 0; iteration < max_iterations; iteration++)
    {
        // Shares of all pages, and the total rank sitting on dead ends.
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

        // Same for every page: teleport part + its part of the dead-end rank.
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
            // Safe to overwrite now: this loop reads only share[], not rank[].
            rank[v] = new_rank;
        }

        iterations_done = iteration + 1;
        final_change = total_change;
        // Stop when the L1 change is small enough (never test for exact equality).
        if (total_change < tolerance)
        {
            has_converged = 1;
            break;
        }
    }
    free(share);
}

// @brief The "remove" step: removes dead ends again and again, because removing a
//        dead end can turn the pages that linked to it into new dead ends.
// @param is_active      [out] 1 for vertices left in the core, 0 for removed ones.
// @param core_degree    [out] Out-degree counting only links to core vertices.
// @param removal_order  [out] Removed vertices, in the order they were removed.
// @return Number of removed vertices.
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
// @param rank          [in/out] Ranks; removed vertices are filled in.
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

// ====================================================================
// Step 5: output
// ====================================================================

// @brief Prints the top_count highest-ranked vertices (ties: lower ID first).
// @param rank Ranks of all vertices.
// @return Nothing.
// Picks the best remaining vertex top_count times; fine for a short top list.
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
// @param rank      Ranks.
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

// @brief Runs the serial PageRank program.
// @param argc Number of arguments.
// @param argv The arguments.
// @return 0 on success, 1 on any error.
int main(int argc, char **argv)
{
    // ---- 1. settings
    if (!read_arguments(argc, argv))
    {
        fprintf(stderr, "Error: %s\n\n", argument_error);
        print_usage(argv[0]);
        return 1;
    }
    if (show_help)
    {
        print_usage(argv[0]);
        return 0;
    }

    // ---- 2. input (timed separately: it is file I/O, not computation)
    double start_time = current_time();
    if (input_file != NULL)
    {
        if (!read_input_file(input_file))
        {
            fprintf(stderr, "Error: Failed to open input file: %s\n", input_file);
            return 1;
        }
        report_malformed_lines();
        if (strict_mode && malformed_count > 0)
            return 1;
        if (declared_vertices > 0 && largest_id >= declared_vertices)
        {
            fprintf(stderr, "Error: input contains vertex ID %lld but --vertices is %d\n", largest_id,
                    declared_vertices);
            return 1;
        }
        num_vertices = (declared_vertices > 0) ? declared_vertices : (int)(largest_id + 1);
    }
    else
    {
        num_vertices = generate_count;
        generate_graph(num_vertices);
    }
    double input_time = current_time() - start_time;

    if (num_vertices == 0)
    {
        fprintf(stderr, "Error: graph is empty: the input has no valid edges "
                        "(use --vertices N to declare a graph of isolated vertices)\n");
        return 1;
    }
    int n = num_vertices;
    long long edges_read = edge_count;

    // ---- 3 + 4. build the graph and run PageRank (this is the timed computation)
    start_time = current_time();
    build_graph();
    free(edge_from);
    free(edge_to);

    double *rank = allocate((size_t)n * sizeof(double));
    char *is_active = allocate((size_t)n);
    int removed = 0;
    if (!remove_dead_ends)
    {
        // Every vertex takes part; dead ends are handled inside the iteration.
        for (int v = 0; v < n; v++)
            is_active[v] = 1;
        power_iteration(rank, is_active, out_degree, n);
    }
    else
    {
        int *core_degree = allocate((size_t)n * sizeof(int));
        int *removal_order = allocate((size_t)n * sizeof(int));
        removed = remove_dead_end_vertices(is_active, core_degree, removal_order);
        if (removed == n)
        {
            fprintf(stderr, "Error: --dead-ends remove: removing dead ends removed every vertex (the graph "
                            "has no cycle), so no core is left to solve; use --dead-ends redistribute\n");
            return 1;
        }
        // The core has no dead ends, so the same iteration solves it.
        power_iteration(rank, is_active, core_degree, n - removed);
        restore_removed_vertices(rank, removal_order, removed);
        free(core_degree);
        free(removal_order);
    }
    double compute_time = current_time() - start_time;

    // ---- 5. output
    double write_time = 0.0;
    if (output_file != NULL)
    {
        start_time = current_time();
        if (!write_ranks(output_file, rank))
        {
            fprintf(stderr, "Error: Failed to write output file: %s\n", output_file);
            return 1;
        }
        write_time = current_time() - start_time;
    }

    long long dead_ends = 0, no_in_links = 0, isolated = 0;
    double rank_sum = 0.0;
    for (int v = 0; v < n; v++)
    {
        int has_no_out = (out_degree[v] == 0);
        int has_no_in = (incoming_start[v + 1] == incoming_start[v]);
        dead_ends += has_no_out;
        no_in_links += has_no_in;
        isolated += (has_no_out && has_no_in);
        rank_sum += rank[v];
    }

    printf("PageRank (serial)\n");
    printf("  Vertices        : %d\n", n);
    printf("  Edges           : %lld (%lld duplicates removed)\n", link_count, edges_read - link_count);
    printf("  Self-loops      : %lld\n", self_loop_count);
    printf("  Dangling nodes  : %lld\n", dead_ends);
    printf("  No in-links     : %lld (isolated: %lld)\n", no_in_links, isolated);
    if (input_file != NULL)
        printf("  Malformed lines : %lld skipped\n", malformed_count);
    if (!remove_dead_ends)
        printf("  Dead ends       : redistributed over all vertices\n");
    else
        printf("  Dead ends       : removed %d vertices, core %d, then restored\n", removed, n - removed);
    printf("  Damping         : %.4f\n", damping);
    printf("  Iterations      : %d / %d%s\n", iterations_done, max_iterations,
           has_converged ? " (converged)" : (tolerance == 0.0 ? " (fixed count)" : " (NOT converged)"));
    printf("  Final L1 diff   : %e\n", final_change);
    printf("  Sum of ranks    : %.8f\n", rank_sum);
    printf("  Time            : compute %.6f s (build + iterate), input %.6f s, output %.6f s\n", compute_time,
           input_time, write_time);
    print_top_vertices(rank);
    if (output_file != NULL)
        printf("\nWrote ranks to %s\n", output_file);

    // One machine-readable line for run.sh.
    printf("TIMING serial compute=%.6f io_read=%.6f io_write=%.6f iters=%d n=%d edges=%lld\n", compute_time,
           input_time, write_time, iterations_done, n, link_count);

    free(rank);
    free(is_active);
    free(incoming_start);
    free(incoming_from);
    free(out_degree);
    return 0;
}
