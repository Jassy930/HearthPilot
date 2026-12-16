#pragma once

#include "deck_inputs.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/script.h>
#include <atomic>
#include <optional>
#include <unordered_map>

namespace recent_graph {
using namespace torch::jit;

// 只拆冻结后独立的 RecentEvents。牌表、计数、加法顺序和动作头仍由本批原图计算。
struct Program {
    GraphExecutor events, body;

    bool split(const std::shared_ptr<Graph>& graph) {
        if (graph->inputs().size() != 2 || graph->outputs().size() != 1) return false;
        auto first = std::make_shared<Graph>(), rest = std::make_shared<Graph>();
        using Map = std::unordered_map<Value*, Value*>;
        Map left, right;
        auto* batch = graph->inputs()[1];
        right[batch] = rest->addInput()->copyMetadata(batch);
        bool attention = false;
        for (Node* n : graph->nodes()) {
            if (!n->blocks().empty()) return false;
            auto clone = [&](Graph& dst, Map& values) {
                auto* copy = dst.insertNode(dst.createClone(n, [&](Value* v) { return values.at(v); }));
                for (size_t i = 0; i < n->outputs().size(); ++i) values[n->output(i)] = copy->output(i);
            };
            if (std::find(n->inputs().begin(), n->inputs().end(), batch) != n->inputs().end()) {
                if (n->kind() != aten::__getitem__ || n->inputs().size() != 2 || n->input(0) != batch) return false;
                auto key = toIValue(n->input(1));
                if (!key || !key->isString()) return false;
                if (key->toStringRef() == "public_summary") {
                    if (!first->inputs().empty()) return false;
                    left[n->output()] = first->addInput()->copyMetadata(n->output());
                    continue;
                }
            }
            bool history = true, state = true;
            for (auto* v : n->inputs()) {
                if (!left.contains(v) && !right.contains(v)) return false;
                history &= left.contains(v);
                state &= right.contains(v);
            }
            if (history && state) {
                if (n->kind() == prim::Constant || n->kind() == prim::ListConstruct) clone(*first, left);
            } else if (history) {
                if (n->kind() == aten::scaled_dot_product_attention) {
                    if (n->inputs().size() < 5) return false;
                    auto p = toIValue(n->input(4));
                    if (!p || !p->isDouble() || p->toDouble() != 0) return false;
                    attention = true;
                } else if (n->kind() != prim::ListConstruct && n->kind() != prim::ListUnpack) {
                    auto* schema = n->maybeSchema();
                    if (!schema || schema->is_mutable() || n->hasSideEffects() || n->isNondeterministic())
                        return false;
                }
                clone(*first, left);
                continue;
            } else if (!state) {
                // 唯一允许的出口是 hist_last + public_events(history) 的第二项。
                if (n->kind() != aten::add || n->inputs().size() != 3 || !first->outputs().empty() ||
                    !right.contains(n->input(0)) || !right.contains(n->input(2))) return false;
                auto* v = n->input(1);
                if (v->node()->kind() != aten::masked_fill || !left.contains(v)) return false;
                first->registerOutput(left.at(v));
                right[v] = rest->addInput()->copyMetadata(v);
            }
            clone(*rest, right);
        }
        auto* output = graph->outputs()[0];
        if (!attention || first->inputs().size() != 1 || first->outputs().size() != 1 || !right.contains(output))
            return false;
        rest->registerOutput(right.at(output));
        first->lint();
        rest->lint();
        events = GraphExecutor(first, "recent_events");
        body = GraphExecutor(rest, "recent_body");
        return true;
    }

    struct Slot {
        int seen = 0;
        at::Tensor host, device, result;
        std::optional<at::cuda::CUDAGraph> graph;
    };
    std::array<Slot, 32> slots{};
    std::atomic<int64_t> calls{0}, captures{0}, replays{0};

    at::Tensor start(std::span<wire::Row*> rows) {
        ++calls;
        auto& s = slots.at(rows.size() - 1);
        if (++s.seen == 1) {
            s.host = at::empty({int64_t(rows.size()), 32}, at::TensorOptions().dtype(at::kLong).pinned_memory(true));
            s.device = at::empty(s.host.sizes(), at::TensorOptions().device(at::kCUDA).dtype(at::kLong));
        }
        // 上批 read 已同步。包括空前缀在内，每一行重新右对齐，不能留用上次的事件。
        auto* dst = s.host.data_ptr<int64_t>();
        std::fill_n(dst, s.host.numel(), 0);
        for (const auto* row : rows) {
            deck_inputs::recent(*row, dst);
            dst += 32;
        }
        if (s.graph) {
            ++replays;
        } else {
            if (s.seen == 5) {
                c10::cuda::getCurrentCUDAStream().synchronize();
                s.graph.emplace().capture_begin();
            }
            s.device.copy_(s.host, true);
            Stack args{s.device};
            events.run(args);
            TORCH_CHECK(args.size() == 1);
            if (!s.graph) return std::move(args[0]).toTensor();
            s.graph->capture_end();
            s.result = std::move(args[0]).toTensor();
            ++captures;
        }
        s.graph->replay();
        return s.result;
    }

    at::Tensor finish(const c10::Dict<std::string, at::Tensor>& gpu, at::Tensor summary) {
        Stack args{gpu, std::move(summary)};
        body.run(args);
        TORCH_CHECK(args.size() == 1);
        return std::move(args[0]).toTensor();
    }
};
}
