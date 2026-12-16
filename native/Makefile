CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra
CUDA_HOME ?= /usr/local/cuda
AOT_CC ?= clang
CPP_SOURCE ?= $(if $(wildcard ../compile.sh),..)

build/matchups: matchups.cpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) $< -o $@

build/check_matchups_zstd: override CPPFLAGS += -DWITH_ZSTD
build/check_matchups_zstd: LDLIBS += -lzstd
build/check_matchups build/check_matchups_zstd: check_matchups.cpp rollout_zstd.h
	mkdir -p build
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) $< -o $@ $(LDFLAGS) -lsimdjson $(LDLIBS)

build/slot_probe.so: slot_probe.cpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -fPIC -shared -Wl,-z,defs $< -o $@ $(LDFLAGS) -lgc -ldl

build/test_slot_probe: test_slot_probe.cpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -UNDEBUG $< -o $@ $(LDFLAGS) -lgc

build/policy_server: policy_server.cpp inference.h deck_inputs.h wire.h
build/policy_server_recent: override CXXFLAGS += -DHEARTHPILOT_RECENT_GRAPH
build/policy_server_recent: policy_server.cpp inference.h recent_graph.h deck_inputs.h wire.h
build/policy_bench: policy_bench.cpp
build/policy_server build/policy_server_recent build/policy_bench:
	test -d "$(LIBTORCH)/include/torch"
	mkdir -p build
	$(CXX) $(CXXFLAGS) -pthread -isystem $(LIBTORCH)/include -isystem $(LIBTORCH)/include/torch/csrc/api/include \
		-isystem $(CUDA_HOME)/include $< -o $@ -L$(LIBTORCH)/lib -Wl,-rpath,$(LIBTORCH)/lib \
		-ltorch -ltorch_cpu -ltorch_cuda -lc10_cuda -lc10 -L$(CUDA_HOME)/lib64 -lcudart

.PHONY: offline check-offline
offline:
	mkdir -p build/offline
	set -e; cd ..; for project in exp/Experiment fasterstone/sim/HsSim/HsSim fasterstone/tests/engine-proof/EngineProof; do \
		name=$${project##*/}; \
		dotnet publish "$$project.csproj" -c Release -r linux-x64 --self-contained true \
			-p:CustomAfterMicrosoftCommonProps="$(CURDIR)/Offline.props" -p:CppCompilerAndLinker="$(AOT_CC)" \
			-o "$(CURDIR)/build/aot/$$name"; \
		install -m755 "$(CURDIR)/build/aot/$$name/$$name" "$(CURDIR)/build/offline/$$name"; \
	done
	cp -R build/aot/EngineProof/event-traces build/aot/EngineProof/legacy-generation-v1.sha256 build/offline/

check-offline: offline
	cd .. && dotnet build exp/Experiment.csproj -c Release
	cd .. && dotnet build fasterstone/tests/engine-proof/EngineProof.csproj -c Release
	bash check_offline.sh

.PHONY: cpp check-cpp sampler
sampler: build/matchups build/check_matchups build/policy_server cpp

cpp:
	mkdir -p build
	set -e; if test -n "$(CPP_SOURCE)"; then \
			out=$$(realpath "$(CPP_SOURCE)"); \
		else \
			out=$$(mktemp -d "$(CURDIR)/build/il2cxx.XXXXXXXX"); \
			echo "C++ sources: $$out"; \
			bash il2cxx/generate.sh "$$out"; \
		fi; \
		bash "$$out/compile.sh"; \
		ln -sfnT "$$out/bin" build/cpp

check-cpp: cpp
	bash check_offline.sh "$(CURDIR)/build/cpp"
