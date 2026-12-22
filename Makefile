CXX      = mpic++
CXXFLAGS = -O3 -std=c++17 -Wall -Wextra
TARGET   = pagerank_mpi
SRC      = pagerank_mpi.cpp
MPIRUN   = mpirun --allow-run-as-root --oversubscribe

.PHONY: all test bench clean

all: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) -o $(TARGET) $(SRC)

test: $(TARGET)
	@echo "=== Test: 1 rank ==="
	$(MPIRUN) -np 1 ./$(TARGET) --input sample_graph.txt --verify
	@echo "\n=== Test: 4 ranks ==="
	$(MPIRUN) -np 4 ./$(TARGET) --input sample_graph.txt --verify
	@echo "\n=== Test: 8 ranks (P > N) ==="
	$(MPIRUN) -np 8 ./$(TARGET) --input sample_graph.txt --verify

bench: $(TARGET)
	@echo "=== Benchmark: 1 rank ==="
	$(MPIRUN) -np 1 ./$(TARGET) --generate 50000 --avg-degree 10 --top 5
	@echo "\n=== Benchmark: 2 ranks ==="
	$(MPIRUN) -np 2 ./$(TARGET) --generate 50000 --avg-degree 10 --top 5
	@echo "\n=== Benchmark: 4 ranks ==="
	$(MPIRUN) -np 4 ./$(TARGET) --generate 50000 --avg-degree 10 --top 5

clean:
	rm -f $(TARGET)
