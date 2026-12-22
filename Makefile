CXX      = mpic++
CXXFLAGS = -O3 -std=c++17 -Wall -Wextra
TARGET   = pagerank_mpi
SRC      = pagerank_mpi.cpp
# OpenMPI launcher by default. For MPICH or MS-MPI: make test MPIRUN=mpiexec
MPIRUN  ?= mpirun --allow-run-as-root --oversubscribe

.PHONY: all test bench clean

all: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) -o $(TARGET) $(SRC)

# Slide examples, edge cases, invalid arguments; each with 1, 2 and 4 processes.
test: $(TARGET)
	MPIRUN="$(MPIRUN)" BIN=./$(TARGET) bash tests/run_tests.sh

bench: $(TARGET)
	@echo "=== Benchmark: 1 rank ==="
	$(MPIRUN) -np 1 ./$(TARGET) --generate 50000 --avg-degree 10 --top 5
	@echo
	@echo "=== Benchmark: 2 ranks ==="
	$(MPIRUN) -np 2 ./$(TARGET) --generate 50000 --avg-degree 10 --top 5
	@echo
	@echo "=== Benchmark: 4 ranks ==="
	$(MPIRUN) -np 4 ./$(TARGET) --generate 50000 --avg-degree 10 --top 5

clean:
	rm -f $(TARGET)
