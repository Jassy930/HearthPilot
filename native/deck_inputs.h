#pragma once

#include "wire.h"
#include <string_view>
#include <utility>

namespace deck_inputs {
using wire::Row;

enum class Mode { off, counts, recent, turns, decay };

inline Mode mode(const wire::Masks& masks, std::string_view manifest) {
    if (!masks.deck_context) return Mode::off;
    if (!masks.history) return manifest == "flat_v1 counts" ? Mode::counts : Mode::off;
    if (manifest == "flat_v1 public_counts") return Mode::counts;
    if (manifest == "flat_v1 recent") return Mode::recent;
    if (manifest == "flat_v1 turns") return Mode::turns;
    if (manifest == "flat_v1 decay") return Mode::decay;
    return Mode::off;
}

constexpr int max_actions = 256;

inline bool supported(const Row& row, Mode mode) {
    if (row.actions() > max_actions) return false;
    for (float x : row.flags)
        if (x != 0 && x != 1) return false;
    if (mode == Mode::decay) {
        int ends = 0;
        for (size_t i = 0; i < row.ev_meta.size(); i += 5) ends += row.ev_meta[i] == 6;
        // 窗口内至多 256 项，乘 2^45 后总和至多 2^53，任意加法顺序都精确。
        if (ends > 45) return false;
    }
    return true;
}

inline void duplicates(const Row& row, float* output, int width) {
    // 使用去掉不可见标记后的指针。指针缺失时才用回退卡号。
    struct Leaf {
        int kind, source, target, position, choice, flags;
        auto operator<=>(const Leaf&) const = default;
    };
    std::array<std::pair<Leaf, int>, max_actions> sorted;
    int n = row.actions();
    for (int i = 0; i < n; ++i) {
        auto a = row.info.data() + 5 * i;
        auto c = row.cards.data() + 2 * i;
        auto f = row.flags.data() + 4 * i;
        sorted[i] = {{a[0], a[1] > 0 ? a[1] : -c[0], a[2] > 0 ? a[2] : -c[1], a[3], a[4],
                      int(8 * f[0] + 4 * f[1] + 2 * f[2] + f[3])}, i};
    }
    std::sort(sorted.begin(), sorted.begin() + n);
    for (int i = 0, end; i < n; i = end) {
        end = i + 1;
        while (end < n && sorted[i].first == sorted[end].first) ++end;
        for (int j = i; j < end; ++j) output[sorted[j].second] = end - i;
    }
    std::fill(output + n, output + width, 1.f);
}

// 只读取通过 deck_v2 校验的窗口。Batch::pack 负责整批清零。
inline int code(const Row& row, int i) {
    return row.ev_meta[5 * i] + 16 * row.ev_meta[5 * i + 1];
}

inline void recent(const Row& row, int64_t* out) {
    int n = row.ev_meta.size() / 5;
    for (int i = std::max(0, n - 32); i < n; ++i) out[32 + i - n] = code(row, i);
}

inline void turns(const Row& row, float* out) {
    int n = row.ev_meta.size() / 5;
    int latest = 0;
    for (int i = 0; i < n; ++i) latest = std::max(latest, int(row.ev_meta[5 * i + 4]));
    for (int i = 0; i < n; ++i) {
        int age = latest - row.ev_meta[5 * i + 4];
        if (age < 8) ++out[32 * age + code(row, i)];
    }
}

inline void decay(const Row& row, double* out) {
    double weight = 1;
    for (int i = int(row.ev_meta.size() / 5) - 1; i >= 0; --i) {
        out[code(row, i)] += weight;
        if (row.ev_meta[5 * i] == 6) weight *= .5;
    }
}
}
