CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra
CUDA_HOME ?= /usr/local/cuda

build/matchups: matchups.cpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) $< -o $@

build/policy_server: policy_server.cpp inference.h wire.h
build/policy_bench: policy_bench.cpp
build/policy_server build/policy_bench:
	test -d "$(LIBTORCH)/include/torch"
	mkdir -p build
	$(CXX) $(CXXFLAGS) -isystem $(LIBTORCH)/include -isystem $(LIBTORCH)/include/torch/csrc/api/include \
		-isystem $(CUDA_HOME)/include $< -o $@ -L$(LIBTORCH)/lib -Wl,-rpath,$(LIBTORCH)/lib \
		-ltorch -ltorch_cpu -ltorch_cuda -lc10_cuda -lc10 -L$(CUDA_HOME)/lib64 -lcudart
