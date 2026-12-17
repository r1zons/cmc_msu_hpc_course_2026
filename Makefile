# GNU make defines CXX=g++ internally. On this macOS development host that name
# is Apple Clang without OpenMP, while Homebrew LLVM is available. Explicit
# command-line or environment CXX values always take precedence.
ifeq ($(origin CXX), default)
ifneq ($(wildcard /usr/local/opt/llvm/bin/clang++),)
CXX := /usr/local/opt/llvm/bin/clang++
else ifneq ($(wildcard /opt/homebrew/opt/llvm/bin/clang++),)
CXX := /opt/homebrew/opt/llvm/bin/clang++
else
CXX := g++
endif
endif
CPPFLAGS ?=
CXXFLAGS ?= -O3 -Wall -Wextra -Wpedantic
OPENMP_FLAGS ?=
LDFLAGS ?=
PYTHON ?= python3
MPICXX ?= mpicxx
NVCC ?= nvcc
ARCH ?= sm_60
HOST_COMP ?= $(if $(CUDA_HOST_CXX),$(CUDA_HOST_CXX),mpicc)
CUDA_FLAGS ?= -O3
MPI_CUDA_CPPFLAGS ?= $(shell $(MPICXX) --showme:compile)
MPI_CUDA_LIBS ?= $(shell $(MPICXX) --showme:link)

# These flags are part of the project contract. Keep them separate from the
# user-configurable flags above so command-line overrides cannot remove them.
override PROJECT_CPPFLAGS := -Iinclude
override PROJECT_CXXFLAGS := -std=c++17
override PROJECT_OPENMP_FLAGS := -fopenmp

BUILD_DIR ?= build
SOLVER := $(BUILD_DIR)/wave_solver
SERIAL_SOLVER := $(BUILD_DIR)/wave_solver_serial
OPTIMIZED_SOLVER := $(BUILD_DIR)/wave_solver_opt
MPI_SOLVER := $(BUILD_DIR)/wave_solver_mpi
PURE_MPI_SOLVER := $(BUILD_DIR)/wave_solver_mpi_pure
CUDA_SOLVER := $(BUILD_DIR)/wave_solver_cuda
MPI_CUDA_SOLVER := $(BUILD_DIR)/wave_solver_mpi_cuda
TEST_RUNNER := $(BUILD_DIR)/test_wave
SERIAL_TEST_RUNNER := $(BUILD_DIR)/test_wave_serial
OPTIMIZED_TEST_RUNNER := $(BUILD_DIR)/test_wave_opt
OPTIMIZED_SERIAL_TEST_RUNNER := $(BUILD_DIR)/test_wave_opt_serial
COMMON_SOURCE := src/wave.cpp
CLI_SOURCE := src/wave_cli.cpp
CLI_HEADER := include/wave_cli.hpp
OPTIMIZED_SOURCE := src/wave_optimized.cpp
CPU_HEADERS := include/wave.hpp include/wave_build.hpp include/wave_timing.hpp
CUDA_HEADERS := $(CPU_HEADERS) $(CLI_HEADER) include/wave_cuda.cuh
CPU_FLAGS = $(PROJECT_CPPFLAGS) $(CPPFLAGS) $(PROJECT_CXXFLAGS) $(CXXFLAGS)
OMP_FLAGS = $(PROJECT_OPENMP_FLAGS) $(OPENMP_FLAGS)

# Escape a flag string first for C++, then for a single shell argument.
escape_cpp = $(subst ",\",$(subst \,\\,$(1)))
shell_quote = '$(subst ','"'"',$(1))'
build_info = -DWAVE_BUILD_FLAGS=$(call shell_quote,"$(call escape_cpp,$(strip $(CPU_FLAGS) $(LDFLAGS) $(1)))")
CUDA_COMPILE = -ccbin "$(HOST_COMP)" -std=c++14 $(PROJECT_CPPFLAGS) $(CUDA_FLAGS) -arch=$(ARCH)
CUDA_MPI_COMPILE = $(patsubst -pthread,-Xcompiler=-pthread,$(MPI_CUDA_CPPFLAGS))
comma := ,
CUDA_MPI_LINK = $(patsubst -Wl$(comma)%,-Xlinker=%,$(patsubst -pthread,-Xcompiler=-pthread,$(MPI_CUDA_LIBS)))
CUDA_HOST_LIBS = -lstdc++ -lm
cuda_build_info = -DWAVE_BUILD_FLAGS=$(call shell_quote,"$(call escape_cpp,$(strip $(NVCC) $(subst ",,$(CUDA_COMPILE)) $(1)))")

.PHONY: all baseline serial openmp optimized mpi mpi-pure hybrid cuda mpi-cuda test test-optimized test-serial test-all test-mpi-infra test-workflows clean

all openmp optimized: $(OPTIMIZED_SOLVER)

baseline: $(SOLVER)

serial: $(SERIAL_SOLVER)

mpi hybrid: $(MPI_SOLVER)

mpi-pure: $(PURE_MPI_SOLVER)

cuda: $(CUDA_SOLVER)
mpi-cuda: $(MPI_CUDA_SOLVER)

$(BUILD_DIR)/wave_mpi_cuda.o: src/wave_mpi_cuda.cu include/wave_cart.hpp $(CUDA_HEADERS) Makefile | $(BUILD_DIR)
	$(NVCC) $(CUDA_COMPILE) $(CUDA_MPI_COMPILE) $(call cuda_build_info,$(CUDA_MPI_COMPILE) $(CUDA_MPI_LINK) $(CUDA_HOST_LIBS)) -c $< -o $@

$(MPI_CUDA_SOLVER): $(BUILD_DIR)/wave_mpi_cuda.o $(BUILD_DIR)/wave_cuda_cpu.o $(BUILD_DIR)/wave_cuda_cli.o
	$(NVCC) -ccbin "$(HOST_COMP)" -arch=$(ARCH) $^ $(CUDA_MPI_LINK) $(CUDA_HOST_LIBS) -o $@

$(BUILD_DIR)/wave_cuda_cpu.o: $(COMMON_SOURCE) $(CPU_HEADERS) Makefile | $(BUILD_DIR)
	$(CXX) $(CPU_FLAGS) -c $(COMMON_SOURCE) -o $@

$(BUILD_DIR)/wave_cuda_cli.o: $(CLI_SOURCE) $(CLI_HEADER) Makefile | $(BUILD_DIR)
	$(CXX) $(CPU_FLAGS) -c $< -o $@

$(CUDA_SOLVER): src/wave_cuda.cu $(BUILD_DIR)/wave_cuda_cpu.o $(BUILD_DIR)/wave_cuda_cli.o $(CUDA_HEADERS) Makefile | $(BUILD_DIR)
	$(NVCC) $(CUDA_COMPILE) $(call cuda_build_info,$(CUDA_HOST_LIBS)) src/wave_cuda.cu $(BUILD_DIR)/wave_cuda_cpu.o $(BUILD_DIR)/wave_cuda_cli.o $(CUDA_HOST_LIBS) -o $@

$(MPI_SOLVER): src/wave_mpi.cpp $(COMMON_SOURCE) $(CLI_SOURCE) $(CPU_HEADERS) $(CLI_HEADER) include/wave_cart.hpp Makefile | $(BUILD_DIR)
	$(MPICXX) $(CPU_FLAGS) $(call build_info,$(OMP_FLAGS)) src/wave_mpi.cpp $(COMMON_SOURCE) $(CLI_SOURCE) $(LDFLAGS) $(OMP_FLAGS) -o $@

$(PURE_MPI_SOLVER): src/wave_mpi.cpp $(COMMON_SOURCE) $(CLI_SOURCE) $(CPU_HEADERS) $(CLI_HEADER) include/wave_cart.hpp Makefile | $(BUILD_DIR)
	$(MPICXX) $(CPU_FLAGS) $(call build_info) src/wave_mpi.cpp $(COMMON_SOURCE) $(CLI_SOURCE) $(LDFLAGS) -o $@

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(SOLVER): src/main.cpp $(COMMON_SOURCE) $(CLI_SOURCE) $(CPU_HEADERS) $(CLI_HEADER) Makefile | $(BUILD_DIR)
	$(CXX) $(CPU_FLAGS) $(call build_info,$(OMP_FLAGS)) src/main.cpp $(COMMON_SOURCE) $(CLI_SOURCE) $(LDFLAGS) $(OMP_FLAGS) -o $@

$(SERIAL_SOLVER): src/main.cpp $(OPTIMIZED_SOURCE) $(COMMON_SOURCE) $(CLI_SOURCE) include/wave_optimized.hpp $(CPU_HEADERS) $(CLI_HEADER) Makefile | $(BUILD_DIR)
	$(CXX) $(CPU_FLAGS) $(call build_info,-DWAVE_OPTIMIZED) -DWAVE_OPTIMIZED src/main.cpp $(OPTIMIZED_SOURCE) $(COMMON_SOURCE) $(CLI_SOURCE) $(LDFLAGS) -o $@

$(OPTIMIZED_SOLVER): src/main.cpp $(OPTIMIZED_SOURCE) $(COMMON_SOURCE) $(CLI_SOURCE) include/wave_optimized.hpp $(CPU_HEADERS) $(CLI_HEADER) Makefile | $(BUILD_DIR)
	$(CXX) $(CPU_FLAGS) $(call build_info,$(OMP_FLAGS)) -DWAVE_OPTIMIZED src/main.cpp $(OPTIMIZED_SOURCE) $(COMMON_SOURCE) $(CLI_SOURCE) $(LDFLAGS) $(OMP_FLAGS) -o $@

$(TEST_RUNNER): tests/test_wave.cpp $(COMMON_SOURCE) $(CPU_HEADERS) | $(BUILD_DIR)
	$(CXX) $(PROJECT_CPPFLAGS) $(CPPFLAGS) $(PROJECT_CXXFLAGS) $(CXXFLAGS) $(PROJECT_OPENMP_FLAGS) $(OPENMP_FLAGS) tests/test_wave.cpp $(COMMON_SOURCE) $(LDFLAGS) $(PROJECT_OPENMP_FLAGS) $(OPENMP_FLAGS) -o $@

$(SERIAL_TEST_RUNNER): tests/test_wave.cpp $(COMMON_SOURCE) $(CPU_HEADERS) | $(BUILD_DIR)
	$(CXX) $(CPU_FLAGS) tests/test_wave.cpp $(COMMON_SOURCE) $(LDFLAGS) -o $@

$(OPTIMIZED_TEST_RUNNER): tests/test_wave_optimized.cpp $(OPTIMIZED_SOURCE) $(COMMON_SOURCE) include/wave_optimized.hpp $(CPU_HEADERS) | $(BUILD_DIR)
	$(CXX) $(PROJECT_CPPFLAGS) $(CPPFLAGS) $(PROJECT_CXXFLAGS) $(CXXFLAGS) $(PROJECT_OPENMP_FLAGS) $(OPENMP_FLAGS) tests/test_wave_optimized.cpp $(OPTIMIZED_SOURCE) $(COMMON_SOURCE) $(LDFLAGS) $(PROJECT_OPENMP_FLAGS) $(OPENMP_FLAGS) -o $@

$(OPTIMIZED_SERIAL_TEST_RUNNER): tests/test_wave_optimized.cpp $(OPTIMIZED_SOURCE) $(COMMON_SOURCE) include/wave_optimized.hpp $(CPU_HEADERS) | $(BUILD_DIR)
	$(CXX) $(CPU_FLAGS) tests/test_wave_optimized.cpp $(OPTIMIZED_SOURCE) $(COMMON_SOURCE) $(LDFLAGS) -o $@

test: $(SOLVER) $(TEST_RUNNER)
	$(TEST_RUNNER)
	sh tests/test_cli.sh $(SOLVER)
	$(PYTHON) tests/test_full_v1_benchmark.py

test-optimized: $(SOLVER) $(OPTIMIZED_SOLVER) $(OPTIMIZED_TEST_RUNNER)
	$(OPTIMIZED_TEST_RUNNER)
	sh tests/test_cli.sh $(OPTIMIZED_SOLVER)
	$(PYTHON) tests/test_optimized_equivalence.py $(SOLVER) $(OPTIMIZED_SOLVER)

test-serial: $(SERIAL_SOLVER) $(SOLVER) $(OPTIMIZED_SOLVER) $(SERIAL_TEST_RUNNER) $(OPTIMIZED_SERIAL_TEST_RUNNER)
	$(SERIAL_TEST_RUNNER)
	$(OPTIMIZED_SERIAL_TEST_RUNNER)
	sh tests/test_cli.sh $(SERIAL_SOLVER) 1
	$(PYTHON) tests/test_serial_optimized.py $(SERIAL_SOLVER) $(SOLVER) $(OPTIMIZED_SOLVER)

test-all: test test-optimized test-serial

test-mpi-infra:
	$(PYTHON) tests/test_mpi_campaign.py

test-workflows:
	$(PYTHON) tests/test_workflows.py

clean:
	rm -f $(SOLVER) $(SERIAL_SOLVER) $(OPTIMIZED_SOLVER) $(MPI_SOLVER) $(PURE_MPI_SOLVER) $(CUDA_SOLVER) $(MPI_CUDA_SOLVER) $(BUILD_DIR)/wave_mpi_cuda.o $(BUILD_DIR)/wave_cuda_cpu.o $(BUILD_DIR)/wave_cuda_cli.o $(TEST_RUNNER) $(SERIAL_TEST_RUNNER) $(OPTIMIZED_TEST_RUNNER) $(OPTIMIZED_SERIAL_TEST_RUNNER)
