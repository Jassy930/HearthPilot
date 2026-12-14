#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/script.h>
#include <chrono>
#include <fstream>
#include <iostream>

using namespace std;
using torch::Tensor;

void benchmark(torch::jit::Module& model, const char* path) {
    ifstream file(path, ios::binary);
    if (!file) throw runtime_error(string("Cannot read ") + path);
    vector<char> buffer(istreambuf_iterator<char>{file}, {});
    auto data = torch::jit::pickle_load(buffer).toGenericDict();
    Tensor expected = data.at("expected").toTensor();
    (void)data.erase("expected");
    auto stream = c10::cuda::getStreamFromPool();
    c10::cuda::CUDAStreamGuard guard(stream);
    c10::Dict<string, Tensor> batch;
    vector<pair<Tensor, Tensor>> transfers;
    for (const auto& item : data) {
        Tensor host = item.value().toTensor().pin_memory();
        auto device = at::empty_like(host, host.options().device(at::kCUDA));
        transfers.emplace_back(host, device);
        batch.insert(item.key().toStringRef(), device);
    }
    auto result = at::empty_like(expected, expected.options().pinned_memory(true));
    auto forward = [&] {
        for (auto& [src, dst] : transfers) dst.copy_(src, true);
        auto output = model.forward({batch}).toTensor();
        result.copy_(output, true);
    };
    for (int i = 0; i < 4; ++i) forward();
    stream.synchronize();
    at::cuda::CUDAGraph graph;
    graph.capture_begin();
    forward();
    graph.capture_end();
    result.fill_(NAN);
    graph.replay();
    stream.synchronize();
    if (!result.equal(expected))
        throw runtime_error(string(path) + ": output differs from eager BF16 reference");

    const int iterations = 200;
    auto start = chrono::steady_clock::now();
    for (int i = 0; i < iterations; ++i) {
        graph.replay();
        stream.synchronize();
    }
    double elapsed = chrono::duration<double>(chrono::steady_clock::now() - start).count();
    cout << "rows=" << result.size(0) << " tokens=" << batch.at("tok_ids").size(1)
         << " actions=" << result.size(1) - 1 << " identical=true ms_per_batch=" << elapsed * 1000 / iterations
         << " rows_per_s=" << result.size(0) * iterations / elapsed << endl;
}

int main(int argc, char** argv) try {
    if (argc < 3) throw invalid_argument("Usage: policy_bench policy.pt batch-*.pt");
    c10::InferenceMode inference;
    torch::jit::setGraphExecutorOptimize(false);
    auto model = torch::jit::load(argv[1], at::kCUDA);
    model.eval();
    for (int i = 2; i < argc; ++i) benchmark(model, argv[i]);
} catch (const exception& e) {
    cerr << e.what() << '\n';
    return 1;
}
