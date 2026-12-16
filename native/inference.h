#pragma once

#include "deck_inputs.h"
#ifdef HEARTHPILOT_RECENT_GRAPH
#include "recent_graph.h"
#endif
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/script.h>
#include <atomic>
#include <deque>
#include <map>
#include <mutex>
#include <optional>
#include <tuple>

namespace inference {
using wire::Row;
using deck_inputs::Mode;
using Rows = std::span<Row*>;
using ExactBatches = std::vector<std::vector<Row*>>;

struct Shape {
    int rows, deck = 0, played = 0, tokens = 0, actions = 0, history;
    auto operator<=>(const Shape&) const = default;

    Shape(Rows batch, bool events) : rows(batch.size()), history(events ? 0 : -1) {
        for (const Row* r : batch) {
            deck = std::max(deck, int(r->deck.size()));
            played = std::max(played, int(r->played.size()));
            tokens = std::max(tokens, int(r->ids.size()));
            actions = std::max(actions, r->actions());
            if (events) history = std::max(history, int(r->ev_src.size()));
        }
    }

    bool bucket(bool policy) {
        if (rows > 128 || deck > 32 || played > 32 || tokens > 64 || actions > 64) return false;
        if (history >= 0) {
            if (rows > (policy ? 16 : 64)) return false;
            rows = policy && rows == 1 ? 1 : rows <= 4 ? 4 : rows <= 16 ? 16 : rows <= 32 ? 32 : 64;
            deck = played = 32;
            tokens = 64;
            actions = policy ? 64 : 0;
            history = history <= 32 ? 32 : history <= 96 ? 96 : 256;
            return rows * history <= 8192 && !(policy && rows > 4 && history > 96);
        }
        rows = rows <= 4 ? 4 : rows <= 16 ? 16 : rows <= 32 ? 32 : rows <= 64 ? 64 : 128;
        deck = played = 32;
        tokens = tokens <= 32 ? 32 : 64;
        if (actions) actions = actions <= 32 ? 32 : 64;
        if (rows * std::max(tokens, actions) > 4096) return false;
        return actions || (rows != 128 && (rows != 4 || tokens != 64));
    }
};

struct Batch {
    Shape shape;
    torch::jit::Method forward;
    c10::Dict<std::string, at::Tensor> cpu, gpu;
    at::Tensor host, device, result;
    at::cuda::CUDAGraph graph;

    Batch(torch::jit::Module& model, Shape s, bool capture, bool context = false, Mode prep = Mode::off)
        : shape(s), forward(model.get_method(prep == Mode::off ? (s.actions ? "forward" : "values")
                                                               : (s.actions ? "prepared_policy" : "prepared_values"))) {
        auto fields = [&](auto add) {
            add("dense", at::kFloat, {128});
            add("deck", at::kLong, {s.deck});
            add("deck_counts", at::kFloat, {s.deck});
            add("played", at::kLong, {s.played});
            add("played_counts", at::kFloat, {s.played});
            add("tok_ids", at::kLong, {s.tokens});
            add("tok_zone", at::kLong, {s.tokens});
            add("tok_slot", at::kLong, {s.tokens});
            add("tok_attrs", at::kFloat, {s.tokens, 44});
            add("tok_comp_ids", at::kLong, {s.tokens, 6});
            add("tok_comp_roles", at::kLong, {s.tokens, 6});
            add("tok_mask", at::kBool, {s.tokens});
            if (context) {
                add("start_rows", at::kLong, {});
                add("event_counts", at::kFloat, {32});
                if (prep != Mode::off && s.actions) add("duplicate_counts", at::kFloat, {s.actions});
                if (prep == Mode::recent) add("public_summary", at::kLong, {32});
                if (prep == Mode::turns) add("public_summary", at::kFloat, {256});
                if (prep == Mode::decay) add("public_summary", at::kDouble, {32});
            }
            if (s.history >= 0) {
                add("ev_src", at::kLong, {s.history});
                add("ev_tgt", at::kLong, {s.history});
                add("ev_meta", at::kLong, {s.history, 5});
                add("ev_delta", at::kFloat, {s.history, 6});
                add("ev_lengths", at::kLong, {});
            }
            if (s.actions) {
                add("act_info", at::kLong, {s.actions, 5});
                add("act_ids", at::kLong, {s.actions, 2});
                add("act_flags", at::kFloat, {s.actions, 4});
                add("act_mask", at::kBool, {s.actions});
            }
        };
        int64_t offset = 0;
        auto field = [&](const char* key, at::ScalarType type, std::vector<int64_t> dims) {
            dims.insert(dims.begin(), s.rows);
            int64_t bytes = c10::elementSize(type) * c10::multiply_integers(dims);
            if (host.defined()) {
                cpu.insert(key, host.narrow(0, offset, bytes).view(type).view(dims));
                gpu.insert(key, device.narrow(0, offset, bytes).view(type).view(dims));
            }
            offset += (bytes + 7) & ~int64_t(7);
        };
        fields(field);
        auto pinned = at::TensorOptions().pinned_memory(true);
        host = at::zeros({offset}, pinned.dtype(at::kByte));
        device = at::empty({offset}, at::TensorOptions().device(at::kCUDA).dtype(at::kByte));
        offset = 0;
        fields(field);
        result = at::empty({s.rows, s.actions + 1}, pinned.dtype(at::kFloat));
        if (!capture) return;
        run();
        run();
        c10::cuda::getCurrentCUDAStream().synchronize();
        graph.capture_begin();
        run();
        graph.capture_end();
    }

    void upload(bool packed_counts) {
        device.copy_(host, true);
        if (packed_counts) gpu.at("event_counts").log1p_();
    }

    void run(bool packed_counts = false) {
        upload(packed_counts);
        result.copy_(forward({gpu}).toTensor(), true);
    }

    void pack(Rows rows) {
        // 每个字段按整批连续排列，一次复制到 GPU。复用时清掉上一批的填充区域。
        std::memset(host.data_ptr(), 0, host.numel());
        auto copy = [&]<class T>(const char* name, T Row::*field) {
            using Value = typename T::value_type;
            using Dest = std::conditional_t<std::is_same_v<Value, float>, float, int64_t>;
            auto view = cpu.at(name);
            if (!view.numel()) return;
            auto dst = view.data_ptr<Dest>();
            for (Row* row : rows) {
                const auto& src = row->*field;
                std::copy(src.begin(), src.end(), dst);
                dst += view.stride(0);
            }
        };
        copy("dense", &Row::dense);
        copy("deck", &Row::deck);
        copy("deck_counts", &Row::deck_counts);
        copy("played", &Row::played);
        copy("played_counts", &Row::played_counts);
        copy("tok_ids", &Row::ids);
        copy("tok_zone", &Row::zones);
        copy("tok_slot", &Row::slots);
        copy("tok_attrs", &Row::attrs);
        copy("tok_comp_ids", &Row::components);
        copy("tok_comp_roles", &Row::roles);
        if (shape.history >= 0) {
            copy("ev_src", &Row::ev_src);
            copy("ev_tgt", &Row::ev_tgt);
            copy("ev_meta", &Row::ev_meta);
            copy("ev_delta", &Row::ev_delta);
            auto lengths = cpu.at("ev_lengths").data_ptr<int64_t>();
            for (Row* row : rows) *lengths++ = row->ev_src.size();
        }
        if (shape.tokens) {
            auto tok = cpu.at("tok_mask").data_ptr<bool>();
            for (Row* row : rows) {
                std::fill_n(tok, row->ids.size(), true);
                tok += shape.tokens;
            }
        }
        if (shape.actions) {
            copy("act_info", &Row::info);
            copy("act_ids", &Row::cards);
            copy("act_flags", &Row::flags);
            auto act = cpu.at("act_mask").data_ptr<bool>();
            for (Row* row : rows) {
                std::fill_n(act, row->actions(), true);
                act += shape.actions;
            }
        }
    }

    void prepare(Rows rows, Mode mode) {
        if (shape.actions) {
            auto counts = cpu.at("duplicate_counts").data_ptr<float>();
            for (Row* row : rows) {
                deck_inputs::duplicates(*row, counts, shape.actions);
                counts += shape.actions;
            }
        }
        auto fill = [&]<class T>(void (*write)(const Row&, T*)) {
            auto view = cpu.at("public_summary");
            auto out = view.data_ptr<T>();
            for (Row* row : rows) {
                write(*row, out);
                out += view.stride(0);
            }
        };
        if (mode == Mode::recent) fill(deck_inputs::recent);
        if (mode == Mode::turns) fill(deck_inputs::turns);
        if (mode == Mode::decay) fill(deck_inputs::decay);
    }

    void predict(Rows rows, bool replay) {
        pack(rows);
        if (replay) graph.replay();
        else run();
        read(rows);
    }

    void read(Rows rows) {
        c10::cuda::getCurrentCUDAStream().synchronize();
        auto out = result.data_ptr<float>();
        for (Row* row : rows) {
            row->output.assign(out, out + 1 + row->actions());
            for (float x : row->output)
                if (!std::isfinite(x)) throw std::runtime_error("Non-finite network output");
            out += shape.actions + 1;
        }
    }
};

// 与原服务 _needs_eager_policy 一致。补齐长度对 BF16 舍入的影响可能改变首选动作。
inline bool retry(const Row& row, bool history) {
    if (row.actions() < 2) return false;
    const auto* logits = row.output.data() + 1;
    int best = std::max_element(logits, logits + row.actions()) - logits;
    int exp;
    std::frexp(logits[best], &exp);
    double ulp = std::ldexp(1., exp - 7);
    double margin = history ? std::max(.03125, 2 * ulp) : std::max(.01, ulp);
    for (int i = 0; i < row.actions(); ++i) {
        if (i == best || double(logits[best]) - logits[i] > margin) continue;
        auto same = [&](const auto& data, int width) {
            return std::equal(&data[i * width], &data[i * width] + width, &data[best * width]);
        };
        if (logits[i] != logits[best] || !same(row.info, 5) || !same(row.cards, 2) || !same(row.flags, 4))
            return true;
    }
    return false;
}

struct Engine {
    torch::jit::Module model;
    const wire::Masks& masks;
    std::map<Shape, Batch> cache;
    int64_t batches = 0, rows = 0, ties = 0;
    std::atomic<int64_t> fallback{0};
    std::mutex capture{};

    using Deck = std::vector<int32_t>;
    using Encoded = std::pair<at::Tensor, at::Tensor>;
    std::map<std::pair<int64_t, int64_t>, std::map<Deck, Encoded>> deck_cache{};
    size_t deck_bytes = 0;

    Encoded encode_decks(const std::map<Deck, int64_t>& decks, int64_t width) {
        // BF16 的舍入随去重后的批量和填充宽度变化。缺一行也按原形状整批计算。
        const int64_t count = decks.size();
        const auto shape = std::pair{count, width};
        auto& cached = deck_cache[shape];
        std::vector<at::Tensor> memory(count), masks(count);
        for (const auto& [deck, index] : decks) {
            auto it = cached.find(deck);
            if (it == cached.end()) {
                auto cards = at::zeros({count, width, 4}, at::kLong);
                for (const auto& [key, row] : decks)
                    std::copy(key.begin(), key.end(), cards.data_ptr<int64_t>() + row * width * 4);
                auto encoded = model.get_method("encode_decks")({cards.to(at::kCUDA)}).toTuple();
                auto data = encoded->elements()[0].toTensor(), mask = encoded->elements()[1].toTensor();
                // 行视图会持有整批存储，按整批字节限制每个模型的缓存。
                constexpr size_t limit = 64 * 1024 * 1024;
                size_t bytes = data.nbytes() + mask.nbytes();
                if (bytes <= limit) {
                    if (deck_bytes + bytes > limit) {
                        deck_cache.clear();
                        deck_bytes = 0;
                    }
                    auto& entries = deck_cache[shape];
                    for (const auto& [key, row] : decks)
                        entries.try_emplace(key, data[row], mask[row]);
                    deck_bytes += bytes;
                }
                return {data, mask};
            }
            std::tie(memory[index], masks[index]) = it->second;
        }
        if (count == 1) return {memory[0].unsqueeze(0), masks[0].unsqueeze(0)};
        return {at::stack(memory), at::stack(masks)};
    }

    Mode prepared = Mode::off;
#ifdef HEARTHPILOT_RECENT_GRAPH
    bool split_recent = false;
    recent_graph::Program policy_events{}, value_events{};
#endif
    std::atomic<int64_t> prepared_rows{0};
    bool enable_deck_graphs = false;
    using DeckShape = std::tuple<Shape, int64_t, int64_t>;
    std::map<DeckShape, Batch> deck_graphs{};
    std::deque<DeckShape> recent{};
    int graph_slots = 0;
    std::atomic<size_t> graph_count{0};

    auto deck_graph(const Shape& s, size_t count, int64_t width) {
        DeckShape key{s, count, width};
        auto it = deck_graphs.find(key);
        bool replay = it != deck_graphs.end();
        // 仅对反复出现的原尺寸录图。此前的普通请求已预热，不额外跑模型。
        if (!replay && deck_graphs.size() < 24 && s.tokens <= 64 && s.actions <= 64 &&
            s.deck <= 64 && s.played <= 64 && width <= 64) {
            int slots = s.rows * std::max({s.tokens, s.actions, s.deck, s.played, int(width)});
            if (graph_slots + slots <= 65536 && std::count(recent.begin(), recent.end(), key) >= 4) {
                it = deck_graphs.try_emplace(key, model, s, false, true, prepared).first;
                graph_slots += slots;
            }
        }
        recent.push_back(key);
        if (recent.size() > 8) recent.pop_front();
        return std::pair{it == deck_graphs.end() ? nullptr : &it->second, replay};
    }

    void predict_exact(Rows batch) {
        // CUDA 全局录图期间，另一条流不能分配内存或同步。
        std::lock_guard lock(capture);
        Shape s(batch, masks.history);
        if (!masks.deck_context) return Batch(model, s, false).predict(batch, false);

        // 起始牌表按照首次出现的顺序去重。BF16 归约和动作头保留实际形状。
        std::map<Deck, int64_t> decks;
        int64_t width = 0;
        auto indices = at::empty({s.rows}, at::kLong);
        auto* index = indices.data_ptr<int64_t>();
        for (auto* row : batch) {
            *index++ = decks.try_emplace(row->starting, decks.size()).first->second;
            width = std::max(width, int64_t(row->starting.size() / 4));
        }
        auto [memory, mask] = encode_decks(decks, width);
        auto fill_counts = [&](at::Tensor events) {
            auto* dst = events.data_ptr<float>();
            for (auto* row : batch) dst = std::copy_n(row->event_counts.begin(), 32, dst);
        };
        bool graphs = enable_deck_graphs && !masks.history;
        bool prepare = prepared != Mode::off;
        if (prepare && !std::ranges::all_of(batch, [&](const Row* r) { return deck_inputs::supported(*r, prepared); })) {
            // 整批走原方法，不能借用同形状的预处理图。
            prepare = graphs = false;
        }
        if (!prepare && !graphs) {
            fallback += batch.size();
            Batch input(model, s, false);
            auto events = at::empty({s.rows, 32}, at::kFloat);
            fill_counts(events);
            input.gpu.insert("start_memory", memory);
            input.gpu.insert("start_mask", mask);
            input.gpu.insert("start_rows", indices.to(at::kCUDA));
            input.gpu.insert("event_counts", events.to(at::kCUDA).log1p());
            return input.predict(batch, false);
        }

        if (prepare) s.history = -1;
        auto fields = prepared;
#ifdef HEARTHPILOT_RECENT_GRAPH
        auto& events = s.actions ? policy_events : value_events;
        at::Tensor summary;
        if (split_recent && prepare && s.rows <= int(events.slots.size())) {
            graphs = false;  // 拆图和整图不能共用录制、重放路径。
            // 同流先发出近期事件计算，CPU 只需准备原计数、重复动作及其余局面。
            summary = events.start(batch);
            fields = Mode::counts;
        }
#endif
        auto [cached, replay] = graphs ? deck_graph(s, decks.size(), width) : std::pair<Batch*, bool>{};
        std::optional<Batch> cold;
        Batch& input = cached ? *cached : cold.emplace(model, s, false, true, fields);
        input.pack(batch);
        if (prepare) input.prepare(batch, fields);
        input.cpu.at("start_rows").copy_(indices);
        fill_counts(input.cpu.at("event_counts"));
        // 牌表内容和行号每批都可能变化，图不得引用已被淘汰的静态编码。
        auto bind = [&](const char* name, const at::Tensor& src) {
            if (!cached) input.gpu.insert(name, src);
            else {
                if (!replay) input.gpu.insert(name, at::empty_like(src));
                input.gpu.at(name).copy_(src, true);
            }
        };
        bind("start_memory", memory);
        bind("start_mask", mask);
#ifdef HEARTHPILOT_RECENT_GRAPH
        if (summary.defined()) {
            input.upload(true);
            input.result.copy_(events.finish(input.gpu, std::move(summary)), true);
        } else
#endif
        if (!replay) {
            if (cached) {
                c10::cuda::getCurrentCUDAStream().synchronize();
                input.graph.capture_begin();
            }
            input.run(true);
            if (cached) {
                input.graph.capture_end();
                ++graph_count;
            }
        }
        if (cached) input.graph.replay();
        input.read(batch);
        if (prepare) prepared_rows += batch.size();
        if (!cached) fallback += batch.size();
    }

    // 同批先放所有根，再按请求顺序放候选。每个候选只与自己的根做交叉注意力。
    void predict_groups(std::span<wire::Request*> requests, int op) {
        while (!requests.empty()) {
            size_t roots = 1, total = requests.front()->rows.size();
            while (roots < requests.size() && total + requests[roots]->rows.size() <= 256)
                total += requests[roots++]->rows.size();
            auto groups = requests.first(roots);
            requests = requests.subspan(roots);
            ++batches;
            rows += total;
            std::vector<Row*> batch;
            std::vector<int64_t> indices;
            batch.reserve(total);
            indices.reserve(total - roots);
            for (auto* g : groups) batch.push_back(&g->rows[0]);
            for (size_t i = 0; i < roots; ++i) {
                for (auto& row : std::span(groups[i]->rows).subspan(1)) {
                    batch.push_back(&row);
                    indices.push_back(i);
                }
            }
            Batch input(model, Shape(batch, masks.history), false);
            input.pack(batch);
            input.device.copy_(input.host, true);
            input.gpu.insert("root_indices", at::tensor(indices, at::kLong).to(at::kCUDA));
            std::string name = op == 4 ? "delta" : "clock";
            if (!input.shape.tokens) name += "_empty";
            auto result = model.get_method(name)({input.gpu}).toTensor().cpu().contiguous();
            const size_t ends = total - roots, clocks = op == 5 ? 3 : 0;
            if (size_t(result.numel()) != 2 * ends + clocks * total)
                throw std::runtime_error("Invalid grouped prediction size");
            auto data = result.data_ptr<float>();
            for (int64_t i = 0; i < result.numel(); ++i)
                if (!std::isfinite(data[i])) throw std::runtime_error("Non-finite grouped prediction");
            size_t offset = 0;
            for (size_t i = 0; i < roots; ++i) {
                const size_t count = groups[i]->rows.size() - 1;
                auto& out = groups[i]->grouped;
                out.clear();
                auto append = [&](const float* p) { out.insert(out.end(), p + offset, p + offset + count); };
                append(data);
                append(data + ends);
                for (size_t k = 0; k < clocks; ++k) {
                    auto field = data + 2 * ends + k * total;
                    out.push_back(field[i]);
                    append(field + roots);
                }
                offset += count;
            }
        }
    }

    void predict(Rows pending, bool policy, ExactBatches& deferred) {
        auto exact = [&](Rows batch) {
            if (masks.history) return predict_exact(batch);
            // 空结果标记需要等待原尺寸前向的请求，保留每一批的行顺序和尺寸。
            for (Row* row : batch) row->output.clear();
            deferred.emplace_back(batch.begin(), batch.end());
        };
        while (!pending.empty()) {
            Rows batch = pending.first(std::min<size_t>(pending.size(), 256));
            pending = pending.subspan(batch.size());
            ++batches;
            rows += batch.size();
            Shape s(batch, masks.history);
            if (masks.deck_context || masks.previous || !s.bucket(policy)) {
                // 多牌组要等异步合批结束后才知道是否有对应的图。
                if (!masks.deck_context) fallback += batch.size();
                exact(batch);
                continue;
            }
            auto it = cache.find(s);
            if (it == cache.end()) {
                std::lock_guard lock(capture);
                it = cache.try_emplace(s, model, s, true).first;
            }
            it->second.predict(batch, true);
            std::vector<Row*> near;
            for (Row* row : batch)
                if (retry(*row, masks.history)) near.push_back(row);
            if (!near.empty()) {
                ties += near.size();
                // 全历史注意力的 BF16 舍入还依赖同批其他行的长度。
                exact(masks.history ? batch : Rows(near));
            }
        }
    }
};
}
