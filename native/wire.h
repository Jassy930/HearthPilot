#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace wire {
static_assert(std::endian::native == std::endian::little);
constexpr int max_frame = 64 << 20;

struct Masks {
    int version, vocab, events;
    bool history, previous, deck_context, skip_burns;
    std::vector<bool> global, eot;
    explicit Masks(const std::string& metadata) {
        std::istringstream in(metadata);
        std::string mode;
        if (!(in >> version >> mode >> vocab >> events) || version < 0 || version > 3 || vocab <= 0 || events <= 0 ||
                (mode != "none" && mode != "full" && mode != "prev_turns" && mode != "deck_v1" && mode != "deck_v2" &&
                 !(version == 3 && mode == "none_v2")))
            throw std::runtime_error("Export the V3 model with exp/export_native_policy.py");
        deck_context = mode == "deck_v1" || mode == "deck_v2";
        skip_burns = deck_context || mode == "none_v2";
        history = mode == "full" || mode == "prev_turns" || mode == "deck_v2";
        previous = mode == "prev_turns";
        for (auto* mask : {&global, &eot}) {
            mask->resize(vocab + 1);
            int count, id;
            if (!(in >> count) || count < 0) throw std::runtime_error("Invalid mask size");
            while (count--) {
                if (!(in >> id) || id <= 0 || id > vocab) throw std::runtime_error("Invalid mask ID");
                (*mask)[id] = true;
            }
        }
    }
};

struct Row {
    std::array<float, 128> dense;
    std::vector<int32_t> starting, event_counts;
    std::vector<int32_t> deck, played, ids, components, cards;
    std::vector<float> deck_counts, played_counts, attrs, flags;
    std::vector<uint8_t> zones, slots, roles;
    std::vector<int32_t> ev_src, ev_tgt;
    std::vector<uint8_t> ev_meta;
    std::vector<float> ev_delta;
    std::vector<int16_t> info;
    std::vector<float> output;
    int actions() const { return info.size() / 5; }
};

enum class Input { policy, value, root, endpoint };

struct Reader {
    std::span<const char> bytes;
    const Masks& masks;

    template<class T> void take(T* dst, size_t n) {
        if (n > bytes.size() / sizeof(T)) throw std::invalid_argument("Truncated frame");
        if (n) std::memcpy(dst, bytes.data(), n * sizeof(T));
        bytes = bytes.subspan(n * sizeof(T));
    }
    template<class T> T get() { T x; take(&x, 1); return x; }
    int count(int limit) {
        int n = get<int32_t>();
        if (n < 0 || n > limit) throw std::invalid_argument("Invalid array length");
        return n;
    }
    template<class T> void read(std::vector<T>& out, size_t n) {
        if (n > bytes.size() / sizeof(T)) throw std::invalid_argument("Truncated array");
        out.resize(n);
        take(out.data(), n);
        if constexpr (std::is_same_v<T, int32_t>) {
            for (int id : out)
                if (id < 0 || id > masks.vocab) throw std::invalid_argument("Invalid card index");
        } else if constexpr (std::is_same_v<T, float>) {
            for (float value : out)
                if (!std::isfinite(value)) throw std::invalid_argument("Non-finite feature");
        }
    }

    static void check_public_history(const Row& r, int n) {
        constexpr std::array<int, 8> kinds{1, 2, 3, 4, 6, 7, 9, 13};
        auto visible = [&](int kind) { return std::ranges::find(kinds, kind) != kinds.end(); };
        auto nonzero = [](auto value) { return std::bit_cast<uint32_t>(value) != 0; };
        if (std::ranges::any_of(r.ev_src, nonzero) || std::ranges::any_of(r.ev_tgt, nonzero) ||
            std::ranges::any_of(r.ev_delta, nonzero))
            throw std::invalid_argument("Unexpected card or delta in public history");
        int64_t total = 0;
        for (int i = 0; i < 32; ++i) {
            if (r.event_counts[i] && !visible(i % 16)) throw std::invalid_argument("Unexpected public event count");
            total += r.event_counts[i];
        }
        // 计数覆盖整个可见前缀。超过窗口后只能逐类核对下界。
        if (n != std::min<int64_t>(total, 256)) throw std::invalid_argument("Incomplete public history");
        std::array<int, 32> seen{};
        for (int i = 0; i < n; ++i) {
            const auto* e = r.ev_meta.data() + 5 * i;
            if (!visible(e[0]) || e[2] || e[3]) throw std::invalid_argument("Unexpected public event metadata");
            int index = e[0] + 16 * e[1];
            if (++seen[index] > r.event_counts[index]) throw std::invalid_argument("Inconsistent public event count");
        }
    }

    bool history(Row& r, Input input) {
        int n = count(256);
        if (masks.history) {
            read(r.ev_src, n);
            read(r.ev_tgt, n);
            r.ev_meta.resize(n * 5);
        } else {
            r.ev_src.clear();
            r.ev_tgt.clear();
            r.ev_meta.clear();
            r.ev_delta.clear();
            for (int i = 0; i < n * 2; ++i) count(masks.vocab);
        }
        bool eot = input == Input::endpoint;
        int last_opp = -1;
        for (int i = 0; i < n; ++i) {
            uint8_t event[5];
            take(event, 5);
            auto [kind, own, side, step, turn] = event;
            if (kind >= masks.events || own > 1 || side >= 7 || step >= 16 || turn >= 64)
                throw std::invalid_argument("Invalid event metadata");
            // 爆牌属于上一动作的结算。旧 none 包保留原判定，分组估值仍按根和候选位置。
            if (input == Input::value && !(masks.skip_burns && kind == 13)) eot = kind == 6 && own == 1;
            if (masks.history) {
                std::copy_n(event, 5, &r.ev_meta[5 * i]);
                if (turn == 0 || (!own && kind != 13)) last_opp = std::max(last_opp, int(turn));
            }
        }
        if (masks.history) {
            read(r.ev_delta, n * 6);
            if (masks.deck_context) check_public_history(r, n);
            if (masks.previous) {
                while (n && r.ev_meta[n * 5 - 1] > last_opp) --n;
                r.ev_src.resize(n);
                r.ev_tgt.resize(n);
                r.ev_meta.resize(n * 5);
                r.ev_delta.resize(n * 6);
            }
        } else {
            for (int i = 0; i < n * 6; ++i)
                if (!std::isfinite(get<float>())) throw std::invalid_argument("Non-finite event delta");
        }
        return eot && masks.version;
    }

    // v1 和 v2 保留槽位次序，只扣掉同区里更靠前的被删标记。
    void compact_slots(Row& r, const std::vector<bool>& strip) {
        for (int zone = 6; zone <= (masks.version == 1 ? 6 : 7); ++zone) {
            std::array<int, 256> removed{};
            for (size_t i = 0; i < r.ids.size(); ++i)
                if (r.zones[i] == zone && strip[r.ids[i]]) ++removed[r.slots[i]];
            int total = 0;
            for (int& x : removed) {
                int here = x;
                x = total;
                total += here;
            }
            if (!total) continue;
            for (size_t i = 0; i < r.ids.size(); ++i) {
                if (r.zones[i] != zone || strip[r.ids[i]]) continue;
                int slot = int(r.slots[i]) - removed[r.slots[i]];
                if (slot < 0) throw std::invalid_argument("Invalid slot after tag stripping");
                r.slots[i] = slot;
            }
        }
    }

    void state(Row& r, Input input) {
        r.output.clear();
        if (masks.deck_context) {
            int n = count(200);
            if (!n) throw std::invalid_argument("Missing starting deck");
            r.starting.resize(n * 4);
            take(r.starting.data(), r.starting.size());
            for (int i = 0; i < n; ++i) {
                const auto* card = r.starting.data() + i * 4;
                auto id = card[0], copies = card[1], owner = card[2], role = card[3];
                if (id < 1 || id > masks.vocab || copies < 1 || copies > 100 || owner < 0 || owner > masks.vocab ||
                        role < 1 || role > 3 || (role == 1) != (owner == 0) ||
                        (i && !std::lexicographical_compare(card - 4, card, card, card + 4)))
                    throw std::invalid_argument("Invalid starting deck row");
            }
            r.event_counts.resize(32);
            take(r.event_counts.data(), r.event_counts.size());
            for (int i = 0; i < 32; ++i) {
                int kind = i % 16, seen = r.event_counts[i];
                if (seen < 0 || (seen && (kind == 0 || kind == 5 || kind == 8 || kind == 10 || kind > 13)))
                    throw std::invalid_argument("Invalid public event count");
            }
        } else {
            r.starting.clear();
            r.event_counts.clear();
        }
        take(r.dense.data(), r.dense.size());
        for (float value : r.dense)
            if (!std::isfinite(value)) throw std::invalid_argument("Non-finite dense feature");
        read(r.deck, count(max_frame / 8));
        read(r.deck_counts, r.deck.size());
        read(r.played, count(max_frame / 8));
        read(r.played_counts, r.played.size());
        const int n = count(32767);
        read(r.ids, n);
        read(r.zones, n);
        read(r.slots, n);
        read(r.attrs, 44 * n);
        read(r.components, 6 * n);
        read(r.roles, 6 * n);
        if (std::any_of(r.roles.begin(), r.roles.end(), [](int role) { return role >= 8; }))
            throw std::invalid_argument("Invalid component role");

        bool eot = history(r, input);
        if (eot) r.dense[76] = 0;
        if (eot && masks.version >= 2) r.dense[107] = 0;
        const auto& strip = eot ? masks.eot : masks.global;
        if (masks.version == 2 || (eot && masks.version == 1)) compact_slots(r, strip);
        std::vector<int16_t> remap(n + 1, -1);
        int kept = 0;
        for (int i = 0; i < n; ++i) {
            int zone = r.zones[i];
            if (zone >= 9) throw std::invalid_argument("Invalid zone");
            if ((zone == 6 || (zone == 7 && masks.version >= 2)) && strip[r.ids[i]]) continue;
            int j = kept++;
            remap[i + 1] = kept;
            r.ids[j] = r.ids[i];
            r.zones[j] = zone;
            r.slots[j] = masks.version == 3 && (zone == 3 || zone == 6 || zone == 7) ? 0 : r.slots[i];
            if (i != j) {
                std::copy_n(&r.attrs[i * 44], 44, &r.attrs[j * 44]);
                std::copy_n(&r.components[i * 6], 6, &r.components[j * 6]);
                std::copy_n(&r.roles[i * 6], 6, &r.roles[j * 6]);
            }
            auto a = &r.attrs[j * 44];
            if (masks.version == 3 && zone == 3) a[9] = 0;
            if (eot && zone == 1) a[11] = 0;
            if (eot && masks.version >= 2 && zone == 3) a[2] = 0;
            if (eot && zone == 6 && a[0] > .5f && (masks.version == 1 || a[3] != 1)) a[9] = 0;
        }
        r.ids.resize(kept);
        r.zones.resize(kept);
        r.slots.resize(kept);
        r.attrs.resize(kept * 44);
        r.components.resize(kept * 6);
        r.roles.resize(kept * 6);
        if (input != Input::policy) {
            // 同一连接会交替发策略和估值，旧动作不能进入下一次合批。
            r.info.clear();
            r.cards.clear();
            r.flags.clear();
            return;
        }
        int actions = count(max_frame / 34);
        read(r.info, actions * 5);
        read(r.cards, actions * 2);
        read(r.flags, actions * 4);
        for (int i = 0; i < actions; ++i) {
            auto action = &r.info[i * 5];
            if (action[0] < 0 || action[0] >= 12) throw std::invalid_argument("Invalid action type");
            for (int k : {1, 2}) {
                if (action[k] > n) throw std::invalid_argument("Invalid action pointer");
                if (action[k] > 0) action[k] = remap[action[k]];
            }
        }
    }
};

struct Request {
private:
    // 连接独占缓冲区，较小的后续批次只暴露本次有效的前缀。
    std::vector<Row> storage;

public:
    int op = 0;
    std::span<Row> rows;
    std::vector<float> grouped;

    Request() = default;
    Request(const Request&) = delete;
    Request& operator=(const Request&) = delete;

    void decode(std::span<const char> bytes, const Masks& masks) {
        Reader reader{bytes, masks};
        int tag = reader.get<uint8_t>();
        op = tag & 0x7f;
        if (bool(tag & 0x80) != masks.deck_context || (masks.deck_context && op > 3))
            throw std::invalid_argument(masks.deck_context && masks.history ? "Policy and deck_v2 request do not match"
                                                                            : "Policy and deck_v1 request do not match");
        if (reader.get<uint8_t>() != 0) throw std::invalid_argument("Only slot 0 is available");
        int n = reader.get<uint16_t>();
        if (op < 1 || op > 5 || (op == 1) != (n == 0))
            throw std::invalid_argument("Invalid inference opcode or count");
        int count = (op == 1 || op >= 4) ? n + 1 : n;
        if (reader.bytes.size() < 528u * count) throw std::invalid_argument("Missing state data");
        if (storage.size() < size_t(count)) storage.resize(count);
        rows = std::span(storage).first(count);
        for (int i = 0; i < count; ++i) {
            auto input = op >= 4 ? (i ? Input::endpoint : Input::root)
                                 : (op == 2 ? Input::value : Input::policy);
            reader.state(rows[i], input);
        }
        if (!reader.bytes.empty()) throw std::invalid_argument("Trailing bytes");
    }

    std::string response() const {
        if (op >= 4) {
            std::string result(1, char(op));
            result.append(reinterpret_cast<const char*>(grouped.data()), grouped.size() * sizeof(float));
            return result;
        }
        std::string result(1, 0);
        auto put = [&](auto x) { result.append(reinterpret_cast<const char*>(&x), sizeof x); };
        if (op != 1) put(int32_t(rows.size()));
        for (const auto& row : rows) {
            put(row.output.at(0));
            if (op != 2) {
                put(int32_t(row.actions()));
                result.append(reinterpret_cast<const char*>(row.output.data() + 1), row.actions() * sizeof(float));
            }
        }
        return result;
    }
};
}
