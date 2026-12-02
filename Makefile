CXX      ?= c++
CXXFLAGS ?= -std=c++17 -O3 -Wall -Wextra -Wpedantic -pthread
INCLUDES := -Icpp/include

BUILD_DIR := build
CORE_SRCS := cpp/src/control_lease_mutex.cpp cpp/src/async_pipeline.cpp
CORE_OBJS := $(patsubst cpp/src/%.cpp,$(BUILD_DIR)/%.o,$(CORE_SRCS))

TEST_BIN  := $(BUILD_DIR)/test_pipeline
BENCH_BIN := $(BUILD_DIR)/bench_pipeline

.PHONY: all test bench clean

all: $(TEST_BIN) $(BENCH_BIN)

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: cpp/src/%.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

$(TEST_BIN): cpp/tests/test_pipeline.cpp $(CORE_OBJS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(INCLUDES) $< $(CORE_OBJS) -o $@

$(BENCH_BIN): cpp/benchmarks/bench_pipeline.cpp $(CORE_OBJS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(INCLUDES) $< $(CORE_OBJS) -o $@

test: $(TEST_BIN)
	./$(TEST_BIN)

bench: $(BENCH_BIN)
	./$(BENCH_BIN)

clean:
	rm -rf $(BUILD_DIR)
